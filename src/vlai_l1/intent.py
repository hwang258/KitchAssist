"""Whole-command parser for the three fixed-station VLAI L1 simulation skills.

One instruction, one fixture. Only explicit open-then-close counts as a cycle.
Cup picking uses the existing lift-and-return routine. No hardware or I/O.
"""

import re
import unicodedata


_ZH_OBJECTS = {
    "fridge": r"(?:(?:左边|左侧)的?)?冰箱(?:的?(?:左(?:侧|边|手边)?的?)?(?:这扇|那扇)?门)?",
    "faucet": r"(?:水槽(?:上|旁边)?的?)?水龙头",
    "cup": r"(?:(?:桌|台|岛台|桌面|台面)上的?)?(?:这个|那个|这只|那只|一个|一只)?(?:水杯|杯子|杯)",
}
_ZH_VERBS = {
    "fridge": (r"(?:打开|开启|拉开|开)", r"(?:关闭|关上|关掉|合上|推上|关好|关)"),
    "faucet": (r"(?:打开|开启|拧开|扭开|开)", r"(?:关闭|关上|关掉|关好|拧紧|拧上|关)"),
}
_ZH_PICK = r"(?:拿起来|拿起|拿|抓起来|抓起|抓取|抓住|抓|夹起来|夹起|夹取|夹住|夹|提起来|提起|拾起|举起|抬起|取起)"
_ZH_RETURN = r"(?:放回(?:去|原位|原处|原地|原来的位置|原位置)?|放下(?:去)?|放到原位)"
_ZH_LINK = r"(?:[,、]?(?:然后再?|接着再?|之后再?|后再?|再|并且?|接下来|随后)[,、]?|[,、])"
_EN_OBJECTS = {
    "fridge": r"(?:(?:the |my )?(?:(?:left(?:-hand)? )?(?:fridge|refrigerator)(?: door)?|"
              r"(?:fridge|refrigerator)(?:'s)? left(?:-hand)? door|left door of the (?:fridge|refrigerator)))",
    "faucet": r"(?:the |my )?(?:(?:kitchen |sink )?(?:faucet|tap))",
    "cup": r"(?:the |my |a |this |that )?(?:water )?(?:cup|mug)(?: on the (?:table|counter|countertop|island))?",
}
_EN_LINK = r"(?: *, *| +)(?:(?:and then|then|and|after that|next) +)?"


def _zh_clause(obj, verb):
    return fr"(?:{verb}(?:一下)?{obj}|(?:把|将)?{obj}{verb})(?:一下|下)?"


def _en_clause(obj, task, opening):
    if task == "fridge":
        verb = r"(?:open|pull open)" if opening else r"(?:close|shut|push shut)"
        return fr"(?:{verb} {obj}|pull {obj} open)" if opening else fr"(?:{verb} {obj}|push {obj} shut)"
    state, verb = ("on", "open") if opening else ("off", "close")
    return fr"(?:{verb} {obj}|(?:turn|switch) (?:{state} {obj}|{obj} {state}))"


def _patterns():
    for task in ("fridge", "faucet"):
        zh, en = _ZH_OBJECTS[task], _EN_OBJECTS[task]
        start, stop = _ZH_VERBS[task]
        zopen, zclose = _zh_clause(zh, start), _zh_clause(zh, stop)
        eopen, eclose = _en_clause(en, task, True), _en_clause(en, task, False)
        yield task, "open", zopen, eopen
        yield task, "close", zclose, eclose
        ending = _zh_clause(r"(?:它|门)" if task == "fridge" else "它", stop)
        zcycle = (fr"(?:先?{zopen}{_ZH_LINK}(?:{stop}(?:一下)?|{ending}|{zclose})|"
                  fr"(?:把|将)?{zh}先{start}{_ZH_LINK}{stop}|"
                  fr"先?{start},?(?:然后再?|接着再?|后再?|再|并且?|随后),?{stop}{zh})")
        epronoun = _en_clause("it" if task == "faucet" else r"(?:it|the door)", task, False)
        bare = r"(?:close|shut)" if task == "fridge" else r"(?:(?:turn|switch) off|close)"
        group = r"open" if task == "fridge" else r"(?:(?:turn|switch) on|open)"
        ecycle = (fr"(?:{eopen}{_EN_LINK}(?:{epronoun}|{eclose}|{bare})|"
                  fr"{group}{_EN_LINK}{bare} {en})")
        if task == "faucet":
            ecycle = (fr"(?:{ecycle}|(?:turn|switch) {en} on (?:and then|then|and) off|"
                      fr"(?:turn|switch) on (?:and then|then|and) off {en})")
        yield task, "cycle", zcycle, fr"(?:first )?{ecycle}"

    zh, en = _ZH_OBJECTS["cup"], _EN_OBJECTS["cup"]
    zpick = _zh_clause(zh, _ZH_PICK)
    zreturn = fr"(?:{_ZH_RETURN}|{_zh_clause('它', _ZH_RETURN)}|{_zh_clause(zh, _ZH_RETURN)})"
    epick = fr"(?:(?:pick up|lift|grasp|grab) {en}|(?:pick|lift) {en} up)"
    ereturn = (fr"(?:(?:put|set|place) (?:it|{en}) (?:back(?: down| in place)?|down)|"
               fr"return (?:it|{en})(?: to its original (?:place|position))?)")
    yield "cup", "pick", fr"(?:先?{zpick}(?:{_ZH_LINK}{zreturn})?)", fr"{epick}(?:{_EN_LINK}{ereturn})?"


_RULES = [(task, action, re.compile(zh), re.compile(en))
          for task, action, zh, en in _patterns()]
_NEGATIVE = re.compile(
    r"不|别|莫|勿|禁止|停止|停下|取消|无需|避免|不用|不要|"
    r"\b(?:no|not|never|stop|cancel|avoid|without|don'?t|can'?t|won'?t)\b"
)


def parse(text: str) -> dict:
    """Return text, task, action. Reject anything outside the finite grammar."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请输入一条抓杯、操作冰箱门或水龙头的指令。")
    if len(text) > 180:
        raise ValueError("指令过长，请只描述一个动作或同一设备的先开后关。")
    s = unicodedata.normalize("NFKC", text).casefold().replace("’", "'").strip()
    if _NEGATIVE.search(s):
        raise ValueError("检测到否定、停止或取消表达，本次不执行。")
    if "右" in s or re.search(r"\bright\b", s):
        raise ValueError("目前只支持冰箱左门，不能指定右门或其他操作方向。")
    if re.search(r"或者|还是|或|任意|随便|\bor\b|[/|]", s):
        raise ValueError("指令有多个选项，请明确一个操作。")
    s = re.sub(r"\s+", " ", s).strip(" ！!。.?？")
    zh = bool(re.search(r"[\u3400-\u9fff]", s))
    if zh:
        s = s.replace(" ", "")
        s = re.sub(r"^(?:你好,?)?(?:麻烦你?|请你?|能否|可以|能|劳烦)?(?:帮我|给我|替我)?[,]?", "", s)
        s = re.sub(r"(?:吧|好吗|可以吗|行吗|吗)?(?:,?谢谢你?)?$", "", s)
    else:
        s = re.sub(r"^(?:please,? )?(?:(?:could|can|would|will) you (?:please )?)?", "", s)
        s = re.sub(r"(?:,? (?:please|thanks|thank you|for me))$", "", s)
        s = re.sub(r"^help me ", "", s)
    kinds = [task for task, rex in (("fridge", r"冰箱|\b(?:fridge|refrigerator)\b"),
                                    ("faucet", r"水龙头|\b(?:faucet|tap)\b"),
                                    ("cup", r"杯|\b(?:cup|mug)\b")) if re.search(rex, s)]
    if len(kinds) > 1:
        raise ValueError("一次只支持一个目标，请把不同任务分开输入。")
    if not kinds:
        raise ValueError("当前只支持冰箱左门、水龙头和杯子，请指明目标。")
    task = kinds[0]
    for name, action, zh_rule, en_rule in _RULES:
        if name == task and (zh_rule if zh else en_rule).fullmatch(s):
            return {"text": text, "task": task, "action": action}
    if task == "cup":
        raise ValueError("杯子只支持抓起后放回原处，暂不支持指定其他放置位置。")
    raise ValueError("请明确选择打开、关闭或先打开再关上同一设备。")
