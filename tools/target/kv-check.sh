# Sourced by the scripts that hand RLLM_KV_FORMAT to a program on the card. A variable that does not
# arrive would measure BF16 and call it FP8.

# kv_ran LOG...  every one of these runs says that it used the KV format that was asked for.
kv_ran() {
    local log got want=${RLLM_KV_FORMAT:-bf16}
    for log in "$@"; do
        got=$(sed -n 's/^KV FORMAT //p' "$log" | sort -u)
        if [[ $got != "$want" ]]; then
            echo "WRONG KV FORMAT: '$got' in $log, asked for $want" >&2
            return 1
        fi
    done
}
