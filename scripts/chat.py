"""Muse Glimmer prompt building / output parsing on token ids."""
import re
EFFORTS = ("low", "medium", "high", "xhigh")

def esc(s):  # same neutralisation as chat_template.jinja
    return s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")

def first_prompt(tok, messages, effort, date):
    """messages: optional system + first user message."""
    s = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, reasoning_effort=effort, current_date=date)
    return tok.encode(s, add_special_tokens=False)

def next_user(tok, content):
    """Ids appended after a completion that ended in <|eot|>."""
    return tok.encode(f"<|start|>user<|message|>{esc(content)}<|eot|><|start|>assistant", add_special_tokens=False)

SEG = re.compile(r"(?:<\|start\|>assistant)?([^<]*)<\|message\|>(.*?)(<\|eom\|>|<\|eot\|>|<\|end_of_text\|>|$)", re.S)
def parse(text):
    """Completion text (special tokens kept) -> (reasoning, content, other recipients)."""
    think, answer, other = [], [], []
    for head, body, _ in SEG.findall(text):
        to = re.search(r"to=(\S+)", head); to = to.group(1) if to else "user"
        if to == "self": think.append(body)
        elif to == "user": answer.append(body)
        else: other.append({"recipient": to, "content": body})
    return "\n".join(think), "\n".join(answer), other
