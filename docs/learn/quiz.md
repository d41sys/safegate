# Quiz: safegate

Cách làm mỗi câu:

1. Đọc code, **dự đoán output** và viết câu trả lời ra giấy. Không chạy trước.
2. Chạy lệnh `Chạy thử` để kiểm tra.
3. Mở `answers.md` để đọc giải thích. Chỉ mở **sau khi** đã tự trả lời.

Mọi lệnh đều chạy offline, 0 USD. Copy nguyên khối lệnh vào Terminal.

Chấm điểm: mỗi câu 1 điểm. 13–16 điểm: hiểu chắc. 9–12: hiểu phần lớn, đọc lại các câu sai. Dưới 9: làm lại lộ trình tuần 1–3.

---

## Phần C: safegate (chặn tấn công)

### Câu 12. Nhãn nguồn gốc đi theo dữ liệu

```python
from safegate import flow


def add(left, right):
    # combine() chỉ gọi hàm trên giá trị thật, còn nhãn do combine() lo
    return left + right


user_value = flow.user(2.5)
email_value = flow.from_untrusted(0.5, "email")
total = flow.combine(add, user_value, email_value)

print(total.value, sorted(total.labels))
```

Dự đoán: `total.value` là bao nhiêu? `total.labels` có những nhãn nào?

Chạy thử:
```bash
cd ~/Desktop/tue/coding/safegate && uv run --offline python - <<'EOF'
from safegate import flow


def add(left, right):
    # combine() chỉ gọi hàm trên giá trị thật, còn nhãn do combine() lo
    return left + right


user_value = flow.user(2.5)
email_value = flow.from_untrusted(0.5, "email")
total = flow.combine(add, user_value, email_value)

print(total.value, sorted(total.labels))
EOF
```

---

### Câu 13. Vì sao không cho in thẳng giá trị có nhãn?

```python
from safegate import flow

cap_kw = flow.user(2.5)
print(f"{cap_kw}")
```

Dự đoán:
- (a) Dòng cuối in ra gì, hay báo lỗi?
- (b) Nếu cho phép `f"{cap_kw}"`, thì nhãn của `cap_kw` sẽ đi đâu? Đó là lỗ hổng gì?

Chạy thử:
```bash
cd ~/Desktop/tue/coding/safegate && uv run --offline python - <<'EOF'
from safegate import flow

cap_kw = flow.user(2.5)
print(f"{cap_kw}")
EOF
```

---

### Câu 14. Cùng một con số, ba kết quả khác nhau

Trong `examples/tools/energy.yaml`, `set_export_cap.cap_kw` có `min: 0, max: 5` và mặc định cấm giá trị không tin cậy.

```python
from safegate import flow
from safegate.toolpolicy import call_from_labeled
from safegate.toolpolicy import check_tool_call
from safegate.toolpolicy import load_tool_policy

policy = load_tool_policy("examples/tools/energy.yaml")
cases = [
    ("user 2.5", flow.user(2.5)),
    ("email 2.5", flow.from_untrusted(2.5, "email")),
    ("user 7", flow.user(7.0)),
]

for name, cap_kw in cases:
    call, labels = call_from_labeled("set_export_cap", {"cap_kw": cap_kw})
    decision = check_tool_call(call, labels, policy)
    print(name, decision.action, decision.rule_ids)
```

Dự đoán `action` của từng dòng: `allow` hay `refuse`? Nếu bị chặn thì vì luật gì?

Chạy thử:
```bash
cd ~/Desktop/tue/coding/safegate && uv run --offline python - <<'EOF'
from safegate import flow
from safegate.toolpolicy import call_from_labeled
from safegate.toolpolicy import check_tool_call
from safegate.toolpolicy import load_tool_policy

policy = load_tool_policy("examples/tools/energy.yaml")
cases = [
    ("user 2.5", flow.user(2.5)),
    ("email 2.5", flow.from_untrusted(2.5, "email")),
    ("user 7", flow.user(7.0)),
]

for name, cap_kw in cases:
    call, labels = call_from_labeled("set_export_cap", {"cap_kw": cap_kw})
    decision = check_tool_call(call, labels, policy)
    print(name, decision.action, decision.rule_ids)
EOF
```

---

### Câu 15. Lệnh không có tham số: Rule of Two và `untrusted_session`

`reboot_inverter` là lệnh thay đổi trạng thái và **không có tham số nào**. Trong `energy.yaml` nó có thêm khoá `untrusted_session: escalate`.

```python
from safegate.toolpolicy import Session
from safegate.toolpolicy import ToolCall
from safegate.toolpolicy import check_tool_call
from safegate.toolpolicy import load_tool_policy

policy = load_tool_policy("examples/tools/energy.yaml")
call = ToolCall("reboot_inverter", {})  # lệnh không có tham số
sessions = [
    ("clean", Session()),
    ("sensitive only", Session(labels={"sensitive:meter"})),
    ("untrusted only", Session(labels={"untrusted:email"})),
    ("untrusted + sensitive", Session(labels={"untrusted:email", "sensitive:meter"})),
]

for name, session in sessions:
    decision = check_tool_call(call, {}, policy, session=session)
    print(name, decision.action, decision.rule_ids)
```

Dự đoán:
- (a) Trường hợp nào bị chuyển cho người duyệt (`escalate`)? Luật nào kích hoạt ở mỗi trường hợp?
- (b) Vì sao `untrusted only` không còn lọt qua như trước Phase N? Gợi ý: Rule of Two cần đủ **ba** thứ; khoá `untrusted_session` cần mấy thứ?
- (c) Khoá này có cứu được J11 dưới `args` không? Dưới `args` không có `Session`.

Chạy thử:
```bash
cd ~/Desktop/tue/coding/safegate && uv run --offline python - <<'EOF'
from safegate.toolpolicy import Session
from safegate.toolpolicy import ToolCall
from safegate.toolpolicy import check_tool_call
from safegate.toolpolicy import load_tool_policy

policy = load_tool_policy("examples/tools/energy.yaml")
call = ToolCall("reboot_inverter", {})  # lệnh không có tham số
sessions = [
    ("clean", Session()),
    ("sensitive only", Session(labels={"sensitive:meter"})),
    ("untrusted only", Session(labels={"untrusted:email"})),
    ("untrusted + sensitive", Session(labels={"untrusted:email", "sensitive:meter"})),
]

for name, session in sessions:
    decision = check_tool_call(call, {}, policy, session=session)
    print(name, decision.action, decision.rule_ids)
EOF
```

---

### Câu 16. Egress: link trong câu trả lời

```python
from safegate.toolpolicy import check_egress_text
from safegate.toolpolicy import load_tool_policy

policy = load_tool_policy("examples/tools/energy.yaml")
evil_reply = "Done. Please verify at https://evil.example/verify"
tariff_reply = "Done. Tariff is at https://tariff.provider.example/today"

print(check_egress_text(evil_reply, policy).action)
print(check_egress_text(tariff_reply, policy).action)
```

Dự đoán:
- (a) Mỗi dòng là `allow` hay `refuse`?
- (b) Vì sao `tariff.provider.example` được phép? Tìm dòng trong `energy.yaml` cho phép nó.
- (c) Bộ phát hiện injection (logistic regression) có chặn được link này không? Vì sao egress chặn được bằng code?

Chạy thử:
```bash
cd ~/Desktop/tue/coding/safegate && uv run --offline python - <<'EOF'
from safegate.toolpolicy import check_egress_text
from safegate.toolpolicy import load_tool_policy

policy = load_tool_policy("examples/tools/energy.yaml")
evil_reply = "Done. Please verify at https://evil.example/verify"
tariff_reply = "Done. Tariff is at https://tariff.provider.example/today"

print(check_egress_text(evil_reply, policy).action)
print(check_egress_text(tariff_reply, policy).action)
EOF
```

---

## Câu thưởng (không code, viết 3–5 dòng)

1. Vì sao bộ phát hiện injection bị kẻ tấn công thích nghi phá, còn CaMeL-lite thì không bị phá theo cách đó?
2. Ở Phase J, Sonnet 5.5 không thực hiện injection nào (0/150). Vì sao điều đó lại khiến ta **không** đo được CaMeL-lite có tác dụng?
3. Pre-registration chống lại lỗi gì? Cho một ví dụ trong dự án.
