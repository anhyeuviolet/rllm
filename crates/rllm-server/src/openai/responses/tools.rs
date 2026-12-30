//! `tools` and `tool_choice` of `/v1/responses`.
use crate::{App, constrain::Choice, error::ApiError, request::Fields};
use serde_json::{Map, Value, json};
use std::{
    collections::{HashMap, HashSet},
    sync::atomic::Ordering::Relaxed,
};

/// The namespace and the name of a tool, by the one name that the model calls it by.
pub type Names = HashMap<String, (String, String)>;

pub struct Tools {
    /// In the form of `/v1/chat/completions`: what the model sees.
    pub chat: Vec<Value>,
    /// As they came, without those that are left out.
    pub given: Vec<Value>,
    pub names: Names,
}

/// The name of a tool of a namespace for the model, as `flat_namespace_tool_name` of vLLM.
pub fn flat(namespace: &str, name: &str) -> String {
    format!("{namespace}__{name}")
}

/// Takes `tools`. Three types get through:
/// - `function`.
/// - `namespace`, a group of functions, each of which the model sees as `<namespace>__<name>`, as
///   in vLLM. Codex sends its tools for sub agents and those of MCP servers so.
/// - web search, which OpenAI runs itself and this server cannot. It is left out, as vLLM does
///   (`get_function_tools`), since Codex offers it unless it is told not to. The answer lists the
///   tools without it.
///
/// Any other type is refused by its name. vLLM leaves the hosted ones out too, but a client that
/// counts on them would never learn why they are not used.
pub fn take(fields: &mut Fields, app: &App) -> Result<Tools, ApiError> {
    let list: Vec<Value> = fields.take("tools")?.unwrap_or_default();
    let mut tools = Tools {
        chat: Vec::new(),
        given: Vec::new(),
        names: Names::new(),
    };
    let mut left_out = 0;
    for (i, tool) in list.into_iter().enumerate() {
        let at = format!("tools.{i}");
        match kind(&tool, &at)? {
            "function" => tools.chat.push(function(&tool, &at, None)?.1),
            "namespace" => namespace(&tool, &at, &mut tools)?,
            kind if kind.starts_with("web_search") => {
                left_out += 1;
                continue;
            }
            other => return Err(unsupported(other, &at)),
        }
        tools.given.push(tool);
    }
    // One name for two tools, one of them in a namespace: a call of it could not be given back.
    let mut seen = HashSet::new();
    for name in tools.chat.iter().map(|tool| &tool["function"]["name"]) {
        let name = name.as_str().unwrap_or_default();
        if !seen.insert(name) && tools.names.contains_key(name) {
            let message = format!("two tools have the name `{name}`");
            return Err(ApiError::bad_request(message).at("tools"));
        }
    }
    if left_out > 0 {
        app.metrics.ignored_fields.fetch_add(left_out, Relaxed);
        eprintln!("ignored tools: {left_out} of web search, which this server does not have");
    }
    Ok(tools)
}

fn namespace(tool: &Value, at: &str, tools: &mut Tools) -> Result<(), ApiError> {
    let name = text(tool, "name", at)?;
    let Some(members) = tool["tools"].as_array() else {
        let at = format!("body.{at}.tools");
        return Err(ApiError::field(
            &at,
            "list_type",
            "Input should be a valid list",
        ));
    };
    for (i, member) in members.iter().enumerate() {
        let at = format!("{at}.tools.{i}");
        let kind = kind(member, &at)?;
        if kind != "function" {
            return Err(unsupported(kind, &at));
        }
        let (own, function) = function(member, &at, Some(name))?;
        tools.chat.push(function);
        tools
            .names
            .insert(flat(name, own), (name.into(), own.into()));
    }
    Ok(())
}

/// The name of a function, and the function in the form of chat, with its fields as vLLM shows them
/// to the model: in this order, and the first two also where the client left them out, as null
/// (`FunctionDefinition` in entrypoints/generate/base/protocol.py).
fn function<'a>(
    tool: &'a Value,
    at: &str,
    namespace: Option<&str>,
) -> Result<(&'a str, Value), ApiError> {
    let name = text(tool, "name", at)?;
    let mut out = Map::new();
    let shown = namespace.map_or_else(|| name.into(), |namespace| flat(namespace, name));
    out.insert("name".into(), json!(shown));
    for field in ["description", "parameters"] {
        out.insert(field.into(), tool.get(field).cloned().unwrap_or_default());
    }
    for field in ["strict", "defer_loading"] {
        if let Some(value) = tool.get(field).filter(|value| !value.is_null()) {
            out.insert(field.into(), value.clone());
        }
    }
    if !out["parameters"].is_object() && !out["parameters"].is_null() {
        let at = format!("body.{at}.parameters");
        let message = "Input should be a valid dictionary";
        return Err(ApiError::field(&at, "dict_type", message));
    }
    Ok((name, json!({"type": "function", "function": out})))
}

fn kind<'a>(tool: &'a Value, at: &str) -> Result<&'a str, ApiError> {
    text(tool, "type", at)
}

fn text<'a>(tool: &'a Value, name: &str, at: &str) -> Result<&'a str, ApiError> {
    let text = tool.get(name).and_then(Value::as_str);
    text.filter(|text| !text.is_empty()).ok_or_else(|| {
        let message = "Field required, a valid string";
        ApiError::field(&format!("body.{at}.{name}"), "missing", message)
    })
}

fn unsupported(kind: &str, at: &str) -> ApiError {
    let message = format!(
        "{at}: tools of the type `{kind}` are not supported, only `function` and `namespace`"
    );
    ApiError::bad_request(message).at(at)
}

/// Judges `tool_choice`, and returns it for the answer too. A tool that it names may be one of a
/// namespace: by the name that the model sees, or by its own if only one namespace has it, as
/// `_resolve_named_tool_choice` of vLLM. The answer has the former. `on`: calls can be forced.
pub fn choice(given: Option<Value>, tools: &Tools, on: bool) -> Result<(Choice, Value), ApiError> {
    let refuse = |message: String| Err(ApiError::bad_request(message).at("tool_choice"));
    let mut given = given.unwrap_or_else(|| json!("auto"));
    match given.as_str() {
        Some("auto") => return Ok((Choice::Auto, given)),
        Some("none") => return Ok((Choice::None, given)),
        _ if !on => return refuse("`tool_choice` may only be \"auto\" or \"none\"".into()),
        Some("required") => return Ok((Choice::Required, given)),
        _ => {}
    }
    let name = given["name"].as_str();
    let Some(name) = name.filter(|name| !name.is_empty() && given["type"] == "function") else {
        return refuse(
            "`tool_choice` may be \"auto\", \"none\", \"required\" or \
             {\"type\": \"function\", \"name\": \"my_function\"}"
                .into(),
        );
    };
    let mut names = tools.chat.iter().map(|tool| &tool["function"]["name"]);
    if names.any(|shown| shown == name) {
        return Ok((Choice::Named(name.into()), given));
    }
    let own =
        |(shown, whole): (&String, &(String, String))| (whole.1 == name).then(|| shown.clone());
    let mut shown: Vec<String> = tools.names.iter().filter_map(own).collect();
    shown.sort();
    match &shown[..] {
        // No such tool, which `Choice::check` says.
        [] => Ok((Choice::Named(name.into()), given)),
        [one] => {
            given["name"] = json!(one);
            Ok((Choice::Named(one.clone()), given))
        }
        several => refuse(format!(
            "`tool_choice` names `{name}`, which more than one namespace has: say which of {}",
            several.join(", ")
        )),
    }
}
