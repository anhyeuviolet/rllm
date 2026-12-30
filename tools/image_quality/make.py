"""Pictures as people send them to an assistant, with questions whose answers are known: screens, code, logs, scanned
notes, charts, forms, diagrams, small print, Vietnamese pages. Every value is drawn at random, so that no answer can be
guessed without the picture. Nothing in them is real.

    python make.py OUT [--seed N]        needs Chrome or Edge, and Pillow for the scans

OUT gets NAME.png or NAME.jpg and cases.json: [{name, file, width, height, questions: [{id, ask, answer, kind}]}].
kind: exact (letters, digits and signs, without case and spaces) or text (a whole passage, judged by its edits).
"""
import argparse
import concurrent.futures
import html
import json
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

BROWSERS = (r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "google-chrome", "chromium")
# Without it a new profile tries to log on to Windows with an empty password, which locks the account.
LOCAL_STATE = '{"password_manager":{"os_password_blank":false,"os_password_last_changed":"15746918400000000"}}'
NAMES = ["Nguyễn Thị Hạnh", "Trần Quốc Bảo", "Lê Minh Đức", "Phạm Thuỳ Dương", "Hoàng Văn Khải", "Vũ Ngọc Ánh", "Đặng Hữu Phước",
         "Bùi Thanh Trúc", "Đỗ Gia Huy", "Ngô Bích Loan", "Dương Tấn Tài", "Lý Mỹ Duyên", "Mai Xuân Trường", "Hồ Kim Ngân", "Phan Đình Tùng"]
GOODS = ["Sơn lót chống kiềm", "Keo dán gạch", "Bột trét ngoại thất", "Chống thấm hai thành phần", "Sơn phủ bóng mờ", "Vữa tự san phẳng",
         "Phụ gia đông cứng nhanh", "Sơn epoxy sàn", "Lưới thuỷ tinh gia cường", "Dung môi pha sơn", "Băng keo giấy", "Con lăn lông ngắn"]
CSS = "*{box-sizing:border-box}body{margin:0;font-family:'Segoe UI',Arial,sans-serif;color:#222;background:#fff}"


def money(n):
    return f"{n:,}".replace(",", ".")


def code(r, head, n=6):
    return head + "-" + "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(n))


def table(rows, head):
    cells = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{cells}</tr>{body}</table>"


def orders(r):
    """An admin page: a menu, four numbers, a table of 16 orders."""
    rows = [(code(r, "DH"), name, r.choice(["Hà Nội", "Đà Nẵng", "Cần Thơ", "Hải Phòng", "Huế"]), money(r.randrange(120, 9900) * 1000),
             r.choice(["Đang giao", "Chờ duyệt", "Hoàn tất", "Đã huỷ"]), f"{r.randrange(1, 29):02}/{r.randrange(1, 13):02}/2026")
            for name in (r.choice(NAMES) for _ in range(16))]
    tiles = [("Đơn hôm nay", str(r.randrange(100, 999))), ("Doanh thu", money(r.randrange(100, 999) * 1_000_000) + " đ"),
             ("Tỷ lệ hoàn", f"{r.randrange(10, 99) / 10:.1f}%".replace(".", ",")), ("Tồn kho thấp", str(r.randrange(10, 99)))]
    body = f"""<style>{CSS}body{{display:flex;background:#f4f6f8;font-size:15px}}nav{{width:220px;height:1080px;background:#1f2d3d;color:#cdd6e0;padding:20px}}
nav p{{margin:14px 0}}main{{flex:1;padding:26px}}.t{{display:flex;gap:18px;margin-bottom:22px}}.t div{{background:#fff;border:1px solid #dde3ea;border-radius:8px;padding:16px;flex:1}}
.t b{{display:block;font-size:26px;margin-top:6px}}table{{width:100%;border-collapse:collapse;background:#fff}}td,th{{border-bottom:1px solid #e4e8ed;padding:11px 14px;text-align:left}}
th{{background:#eef2f6}}</style><nav><h2>Kho Bình An</h2><p>Tổng quan</p><p>Đơn hàng</p><p>Khách hàng</p><p>Kho</p><p>Báo cáo</p></nav>
<main><div class=t>{''.join(f'<div>{a}<b>{b}</b></div>' for a, b in tiles)}</div>{table(rows, ['Mã đơn', 'Khách hàng', 'Nơi giao', 'Tổng tiền', 'Trạng thái', 'Ngày'])}</main>"""
    one, two, three = r.sample(rows, 3)
    return body, 1920, 1080, "png", [
        (f"Đơn {one[0]} có tổng tiền bao nhiêu?", one[3]), (f"Đơn {two[0]} giao ngày nào? Trả lời dạng ngày/tháng/năm.", two[5]),
        (f"Mã đơn ở dòng thứ {rows.index(three) + 1} của bảng là gì?", three[0]), (f"Ô \"{tiles[2][0]}\" ghi số nào?", tiles[2][1]),
        ("Có bao nhiêu đơn ở trạng thái \"Đã huỷ\"? Chỉ trả lời số.", str(sum(x[4] == "Đã huỷ" for x in rows)))]


def source(r):
    """An editor with a dark theme, line numbers and one comparison that matters."""
    limit, port, retry = r.randrange(1000, 9999), r.randrange(2000, 65000), r.randrange(3, 19)
    name, sign, key = r.choice(["quota", "budget", "credit"]), r.choice([">", ">=", "<", "<="]), code(r, "cfg", 8).lower()
    lines = ["import json", "import time", "from dataclasses import dataclass", "", "", "@dataclass", "class Settings:", f"    port: int = {port}",
             f"    max_retry: int = {retry}", f"    profile: str = \"{key}\"", "", "", f"def may_run(used, {name}):", "    \"\"\"Whether one more job fits.\"\"\"",
             "    if used < 0:", "        raise ValueError(\"used is negative\")", f"    return used {sign} {name}", "", "", "def wait(step):",
             f"    delay = min({limit}, 25 * 2 ** step)", "    time.sleep(delay / 1000)", "    return delay", "", "", "def load(path):",
             "    with open(path, encoding=\"utf-8\") as f:", "        data = json.load(f)", "    return Settings(**data)"]
    rows = "".join(f"<div><i>{n}</i>{html.escape(x) or '&nbsp;'}</div>" for n, x in enumerate(lines, 1))
    body = f"""<style>{CSS}body{{background:#1e1e1e;color:#d4d4d4;font:15px/24px Consolas,monospace;white-space:pre}}header{{background:#333;padding:8px 18px;font-family:'Segoe UI'}}
i{{display:inline-block;width:54px;text-align:right;margin-right:22px;color:#858585;font-style:normal}}</style><header>worker.py</header>{rows}"""
    return body, 1280, 760, "png", [
        ("Giá trị mặc định của port là bao nhiêu?", str(port)), ("Trong hàm may_run, câu lệnh return dùng phép so sánh nào? Chỉ trả lời đúng ký hiệu.", sign),
        ("Giá trị mặc định của profile là gì?", key), ("Hàm wait giới hạn delay tối đa bao nhiêu?", str(limit)),
        ("Dòng số bao nhiêu chứa \"def load(path):\"? Chỉ trả lời số.", str(lines.index("def load(path):") + 1))]


def terminal(r):
    """A build log with one error among warnings."""
    line, column, exit_code, pid = r.randrange(100, 2000), r.randrange(4, 90), r.randrange(2, 120), r.randrange(10000, 99999)
    commit, seconds = "".join(r.choice("0123456789abcdef") for _ in range(12)), f"{r.randrange(100, 999) / 10:.1f}"
    text = [f"$ ./build.sh --release --commit {commit}", "[ 3%] configure: ok", "[17%] compiling core/queue.cpp", "[29%] compiling core/pages.cpp",
            f"core/pages.cpp:{line + 41}:9: warning: unused variable 'spare' [-Wunused-variable]", "[44%] compiling net/session.cpp",
            f"net/session.cpp:{line}:{column}: error: no matching function for call to 'reserve_slot(int, bool)'",
            "    note: candidate expects 3 arguments, 2 provided", "[52%] compiling net/router.cpp",
            f"net/router.cpp:{line - 57}:21: warning: comparison of integers of different signs [-Wsign-compare]",
            f"build failed after {seconds} s, exit code {exit_code} (pid {pid})", "$ _"]
    body = f"""<style>{CSS}body{{background:#0c0c0c;color:#ccc;font:16px/25px Consolas,monospace;padding:18px;white-space:pre-wrap}}</style>{html.escape(chr(10).join(text))}"""
    return body, 1200, 420, "png", [
        ("Lỗi (error) nằm ở tệp nào, dòng nào? Trả lời dạng tệp:dòng.", f"net/session.cpp:{line}"), ("Mã thoát (exit code) là bao nhiêu?", str(exit_code)),
        ("Mã commit truyền cho build.sh là gì?", commit), ("Có bao nhiêu cảnh báo (warning)? Chỉ trả lời số.", "2"),
        ("Lần dựng chạy bao nhiêu giây trước khi hỏng? Chỉ trả lời số.", seconds)]


def note(r):
    """A delivery note on A4, turned a little and saved as a poor JPEG, as a scan is."""
    rows = [(n, g, r.choice(["Thùng", "Bao", "Cuộn", "Can"]), r.randrange(2, 95), r.randrange(45, 980) * 1000) for n, g in enumerate(r.sample(GOODS, 8), 1)]
    total, number, plate = sum(x[3] * x[4] for x in rows), code(r, "PGH", 7), f"{r.randrange(29, 99)}C-{r.randrange(100, 999)}.{r.randrange(10, 99)}"
    lines = [(a, b, c, d, money(e), money(d * e)) for a, b, c, d, e in rows]
    who = r.choice(NAMES)
    body = f"""<style>{CSS}body{{font:19px/1.5 'Times New Roman',serif;padding:90px 80px;transform:rotate({r.choice([-0.9, 0.8, 1.1])}deg)}}h1{{text-align:center;font-size:32px;margin:30px 0 4px}}
table{{width:100%;border-collapse:collapse;margin:24px 0}}td,th{{border:1px solid #333;padding:9px}}td:nth-child(n+4){{text-align:right}}.s{{display:flex;justify-content:space-around;margin-top:60px;text-align:center}}</style>
<b>CÔNG TY TNHH VẬT LIỆU BÌNH AN</b><br>Khu công nghiệp Phú Lộc, đường số 7<h1>PHIẾU GIAO HÀNG</h1><center>Số: {number}</center>
<p>Người nhận: {who}<br>Biển số xe: {plate}</p>{table(lines, ['STT', 'Tên hàng', 'ĐVT', 'Số lượng', 'Đơn giá', 'Thành tiền'])}
<p align=right><b>Tổng cộng: {money(total)} đồng</b></p><div class=s><div>Người giao<br><i>(ký, họ tên)</i></div><div>Người nhận<br><i>(ký, họ tên)</i></div></div>"""
    x, y = r.sample(lines, 2)
    return body, 1240, 1754, "scan", [
        ("Số phiếu giao hàng là gì?", number), ("Biển số xe là gì?", plate), (f"Số lượng của mặt hàng \"{x[1]}\" là bao nhiêu? Chỉ trả lời số.", str(x[3])),
        (f"Đơn giá của mặt hàng \"{y[1]}\" là bao nhiêu?", y[4]), ("Tổng cộng bao nhiêu đồng?", money(total)), ("Người nhận tên gì?", who)]


def dense(r):
    """A sheet of 34 rows of numbers in small print."""
    head = ["Mã", "T1", "T2", "T3", "T4", "T5", "T6", "Tổng"]
    rows = []
    for _ in range(34):
        v = [r.randrange(100, 9999) for _ in range(6)]
        rows.append([code(r, "SP", 5), *v, sum(v)])
    body = f"""<style>{CSS}body{{font-size:12px;padding:14px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbb;padding:3px 8px;text-align:right}}
td:first-child{{text-align:left}}tr:nth-child(odd){{background:#f6f6f6}}</style><h3>Sản lượng theo tháng</h3>{table(rows, head)}"""
    a, b, c = r.sample(rows, 3)
    return body, 1000, 900, "png", [
        (f"Sản lượng tháng T4 của mã {a[0]} là bao nhiêu?", str(a[4])), (f"Tổng của mã {b[0]} là bao nhiêu?", str(b[7])),
        (f"Sản lượng tháng T1 của mã {c[0]} là bao nhiêu?", str(c[1])), ("Mã nào có tổng lớn nhất?", max(rows, key=lambda x: x[7])[0])]


def chart(r):
    """Bars with their values and a line without them."""
    places = r.sample(["Hà Nội", "Đà Nẵng", "Cần Thơ", "Hải Phòng", "Huế", "Vinh", "Nha Trang"], 6)
    v = r.sample(range(12, 98), 6)
    colours = ["#4472c4", "#ed7d31", "#70ad47", "#ffc000", "#7030a0", "#c00000"]
    r.shuffle(colours)
    bars = "".join(f"<rect x={110 + 180 * i} y={560 - 4.8 * n} width=110 height={4.8 * n} fill='{c}'/><text x={165 + 180 * i} y={550 - 4.8 * n} text-anchor=middle font-size=22>{n}</text>"
                   f"<text x={165 + 180 * i} y=595 text-anchor=middle font-size=20>{p}</text>" for i, (n, p, c) in enumerate(zip(v, places, colours)))
    body = f"""<style>{CSS}</style><svg width=1280 height=720 font-family='Segoe UI'><text x=640 y=48 text-anchor=middle font-size=28 font-weight=600>Số khiếu nại theo chi nhánh</text>
<line x1=80 y1=560 x2=1210 y2=560 stroke=#444 />{bars}<text x=640 y=680 text-anchor=middle font-size=16 fill=#777>Nguồn: số liệu tự tạo</text></svg>"""
    order = sorted(zip(v, places))
    names = {"#4472c4": "xanh dương", "#ed7d31": "cam", "#70ad47": "xanh lá", "#ffc000": "vàng", "#7030a0": "tím", "#c00000": "đỏ"}
    pick = r.randrange(6)
    return body, 1280, 720, "png", [
        (f"Chi nhánh {places[pick]} có bao nhiêu khiếu nại?", str(v[pick])), ("Tên chi nhánh có nhiều khiếu nại nhất là gì?", order[-1][1]),
        ("Tên chi nhánh có số khiếu nại ít thứ hai là gì?", order[1][1]), (f"Cột của {places[(pick + 2) % 6]} màu gì? Chọn một: xanh dương, cam, xanh lá, vàng, tím, đỏ.", names[colours[(pick + 2) % 6]]),
        ("Hiệu giữa số lớn nhất và nhỏ nhất là bao nhiêu?", str(order[-1][0] - order[0][0]))]


def form(r):
    """Settings: switches, boxes and a radio group."""
    items = r.sample(["Gửi email khi có đơn mới", "Tự động in phiếu", "Cho phép sửa giá", "Khoá đơn sau 24 giờ", "Báo khi tồn kho thấp", "Ẩn khách không hoạt động",
                      "Yêu cầu mã xác nhận", "Đồng bộ mỗi giờ"], 7)
    on = [r.random() < .5 for _ in items]
    while not 2 <= sum(on) <= 5:
        on = [r.random() < .5 for _ in items]
    roles, role, minutes = ["Nhân viên", "Trưởng kho", "Kế toán", "Quản trị"], r.randrange(4), r.randrange(11, 89)
    box = "".join(f"<p><input type=checkbox {'checked' if x else ''}> {i}</p>" for i, x in zip(items, on))
    radio = "".join(f"<label><input type=radio {'checked' if i == role else ''} name=r{i}> {x}</label>&emsp;" for i, x in enumerate(roles))
    body = f"""<style>{CSS}body{{padding:30px 40px;font-size:17px}}input{{width:17px;height:17px;vertical-align:-2px;margin-right:8px}}.n{{border:1px solid #999;padding:5px 12px;border-radius:4px}}</style>
<h2>Cài đặt chi nhánh</h2>{box}<h3>Vai trò mặc định</h3><p>{radio}</p><p>Tự đăng xuất sau <span class=n>{minutes}</span> phút</p>"""
    a, b = r.sample(range(7), 2)
    say = {True: "có", False: "không"}
    return body, 800, 620, "png", [
        (f"Mục \"{items[a]}\" có được đánh dấu không? Trả lời: có hoặc không.", say[on[a]]), (f"Mục \"{items[b]}\" có được đánh dấu không? Trả lời: có hoặc không.", say[on[b]]),
        ("Có bao nhiêu ô vuông được đánh dấu? Chỉ trả lời số.", str(sum(on))), ("Vai trò mặc định đang chọn là gì?", roles[role]), ("Tự đăng xuất sau bao nhiêu phút?", str(minutes))]


def diagram(r):
    """Six boxes and the arrows between them."""
    names = r.sample(["Cổng vào", "Hàng đợi", "Bộ đọc", "Kho đệm", "Bộ sinh", "Nhật ký", "Kiểm lỗi"], 6)
    at = [(80, 90), (500, 90), (920, 90), (80, 400), (500, 400), (920, 400)]
    edges = r.sample([(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)], 5)
    edges = [e if r.random() < .5 else e[::-1] for e in edges]
    ports = r.sample(range(1000, 9999), 6)
    lines = ""
    for a, b in edges:
        (x1, y1), (x2, y2) = at[a], at[b]
        if y1 == y2:
            s, e = ((x1 + 260, y1 + 60), (x2 - 8, y2 + 60)) if x1 < x2 else ((x1, y1 + 60), (x2 + 268, y2 + 60))
        else:
            s, e = ((x1 + 130, y1 + 120), (x2 + 130, y2 - 8)) if y1 < y2 else ((x1 + 130, y1), (x2 + 130, y2 + 128))
        lines += f"<line x1={s[0]} y1={s[1]} x2={e[0]} y2={e[1]} stroke=#333 stroke-width=3 marker-end='url(#a)'/>"
    boxes = "".join(f"<rect x={x} y={y} width=260 height=120 rx=10 fill=#e8f0fe stroke=#3367d6 stroke-width=2 /><text x={x + 130} y={y + 55} text-anchor=middle font-size=24>{n}</text>"
                    f"<text x={x + 130} y={y + 90} text-anchor=middle font-size=18 fill=#555>cổng {p}</text>" for (x, y), n, p in zip(at, names, ports))
    body = f"""<style>{CSS}</style><svg width=1260 height=600 font-family='Segoe UI'><defs><marker id=a markerWidth=10 markerHeight=10 refX=7 refY=4 orient=auto><path d='M0,0 L8,4 L0,8 z' fill=#333 /></marker></defs>{lines}{boxes}</svg>"""
    a, b = r.choice(edges)
    k = r.randrange(6)
    return body, 1260, 600, "png", [
        (f"\"{names[k]}\" ghi cổng số mấy?", str(ports[k])), ("Có bao nhiêu mũi tên? Chỉ trả lời số.", "5"),
        (f"Giữa \"{names[a]}\" và \"{names[b]}\", mũi tên đi từ ô nào? Chỉ trả lời tên ô.", names[a])]


WORDS = ("Kho hàng mở cửa lúc bảy giờ sáng", "Người trực ca phải ký sổ trước khi rời vị trí", "Mọi thùng sơn được xếp cách tường ít nhất hai mươi phân",
         "Hàng dễ cháy để riêng ở dãy cuối", "Nhiệt độ trong kho được ghi hai lần mỗi ngày", "Phiếu xuất không có chữ ký thì không được giao",
         "Xe nâng chỉ chạy trong vạch vàng", "Nắp thùng bị phồng phải báo ngay cho quản lý", "Cửa thoát hiểm luôn để trống", "Găng tay hỏng được thay trong ngày",
         "Khách tới nhận hàng chờ ở phòng ngoài", "Mỗi quý kiểm kê toàn bộ một lần")


def page(r):
    """A page of rules in Vietnamese, to be copied word by word."""
    parts = [f"{x} (mã {r.randrange(100, 999)})." for x in r.sample(WORDS, 7)]
    body = f"""<style>{CSS}body{{font:21px/1.75 'Times New Roman',serif;padding:60px 70px}}</style><h2 style='text-align:center'>NỘI QUY KHO</h2>{''.join(f'<p>{p}</p>' for p in parts)}"""
    return body, 1000, 760, "jpg", [("Chép lại nguyên văn bảy câu trong ảnh, không chép tiêu đề, mỗi câu một dòng, không thêm gì.", "\n".join(parts), "text")]


def small(r):
    """Fine print in grey, 11 pixels high."""
    serial, volts, made = code(r, "SN", 10), f"{r.randrange(100, 240)}", f"{r.randrange(1, 13):02}/{r.randrange(2019, 2027)}"
    other = [code(r, "LOT", 6), f"IP{r.randrange(20, 69)}", f"{r.randrange(2, 90) / 10:.1f} kg"]
    body = f"""<style>{CSS}body{{font-size:11px;color:#6a6a6a;padding:26px;line-height:1.5}}</style><b style='font-size:17px;color:#222'>Máy khuấy sơn cầm tay</b><p>Số sê-ri: {serial}<br>Lô: {other[0]}<br>Điện áp: {volts} V ~ 50 Hz<br>
Cấp bảo vệ: {other[1]}<br>Khối lượng: {other[2]}<br>Tháng sản xuất: {made}</p><p>Không rửa bằng nước. Rút phích cắm trước khi thay cánh khuấy. Để xa tầm tay trẻ em.</p>"""
    return body, 520, 260, "png", [("Số sê-ri là gì?", serial), ("Điện áp bao nhiêu vôn? Chỉ trả lời số.", volts), ("Tháng sản xuất là tháng nào? Trả lời dạng tháng/năm.", made), ("Số lô là gì?", other[0])]


def long_page(r):
    """A chat page 3,600 pixels high, with what is asked near its top, middle and end."""
    marks = {k: code(r, "HT", 5) for k in (2, 13, 24)}
    told = []
    for k in range(27):
        who = NAMES[k % 5]
        said = r.choice(WORDS) + "." + (f" Mã hỗ trợ của yêu cầu này là {marks[k]}." if k in marks else "")
        told.append(f"<div class={'a' if k % 2 else 'b'}><b>{who}</b> <small>{8 + k * 17 // 60:02}:{k * 17 % 60:02}</small><br>{said}</div>")
    body = f"""<style>{CSS}body{{background:#eef1f4;padding:20px;font-size:16px;line-height:1.5}}div{{background:#fff;border-radius:10px;padding:14px 18px;margin:14px 0;width:640px;height:112px}}.a{{margin-left:300px;background:#dcf0ff}}</style>{''.join(told)}"""
    return body, 1000, 3600, "png", [(f"Tin nhắn lúc {8 + k * 17 // 60:02}:{k * 17 % 60:02} ghi mã hỗ trợ nào?", m) for k, m in marks.items()]


KINDS = (orders, source, terminal, note, dense, chart, form, diagram, page, small, long_page)


def browser():
    for name in BROWSERS:
        found = name if Path(name).exists() else shutil.which(name)
        if found:
            return found
    raise SystemExit("no Chrome or Edge")


def shot(exe, work, name, body, width, height):
    """One picture by a browser of its own, with a profile of its own, so that several run at once."""
    folder = work / name
    profile = folder / "profile"
    profile.mkdir(parents=True)
    (profile / "Local State").write_text(LOCAL_STATE, encoding="utf-8")
    source_file, out = folder / "page.html", folder / "page.png"
    source_file.write_text(f"<!doctype html><meta charset=utf-8>{body}", encoding="utf-8")
    subprocess.run([exe, "--headless=new", f"--user-data-dir={profile}", "--no-first-run", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                    f"--window-size={width},{height}", f"--screenshot={out}", source_file.as_uri()], check=True, capture_output=True, timeout=90)
    if not out.exists():
        raise SystemExit(f"no picture for {name}")
    return out


def main():
    parser = argparse.ArgumentParser(prog="make.py")
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--each", type=int, default=8, help="pictures of each kind")
    args = parser.parse_args()
    from PIL import Image, ImageFilter
    args.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="rllm-pictures-"))
    exe, cases = browser(), []
    try:
        jobs = [(f"{kind.__name__}-{n}", kind) for kind in KINDS for n in range(1, args.each + 1)]
        made = {name: kind(random.Random(f"{args.seed} {name}")) for name, kind in jobs}
        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            shots = {name: pool.submit(shot, exe, work, name, *made[name][:3]) for name in made}
        for name, (_, width, height, form_, questions) in made.items():
            picture = Image.open(shots[name].result()).convert("RGB")
            assert picture.size == (width, height), (name, picture.size)
            if form_ == "png":
                out = args.out / f"{name}.png"
                picture.save(out, optimize=True)
            else:
                if form_ == "scan":
                    picture = picture.filter(ImageFilter.GaussianBlur(0.6))
                out = args.out / f"{name}.jpg"
                picture.save(out, quality=62 if form_ == "scan" else 85)
            cases.append(dict(name=name, file=out.name, width=width, height=height, questions=[
                dict(id=f"{name}.{k}", ask=q[0], answer=q[1], kind=q[2] if len(q) > 2 else "exact") for k, q in enumerate(questions, 1)]))
            print(name, picture.size, f"{out.stat().st_size >> 10} KB", len(questions), "questions")
    finally:
        for _ in range(20):
            try:
                shutil.rmtree(work)
                break
            except OSError:
                time.sleep(.5)
    (args.out / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(cases), "pictures,", sum(len(c["questions"]) for c in cases), "questions")


if __name__ == "__main__":
    main()
