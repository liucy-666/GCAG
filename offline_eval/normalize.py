"""Deterministic normalization of free-text judge observations.

The observer model (GLM-5.3-flash) answers in free text inside a fixed JSON
schema.  This module maps that text onto a small bilingual canonical
vocabulary (color / material / pattern / texture / component / shape and a few
spatial relations) so the scorer can compare it with the private
``accepted_visual_variants`` / ``visual_requirement`` standard.

Design rules:
- No model calls, no randomness, no third-party imports (stdlib only).
- Matching is deliberately conservative: a clear mismatch yields
  ``not_satisfied``; anything the rule cannot decide yields ``unresolved`` so
  the CFF-L/CFF-U bounds stay honest.
- ``accepted_visual_variants`` are canonical attribute terms.  ``variant_mode``
  is either ``any_of`` (satisfied when at least one variant matches; covers
  "A or B" / "such as A, B") or ``all_of`` (every listed variant must match;
  conjunctive descriptions such as "cobalt blue on white").
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

# ---------------------------------------------------------------------------
# Canonical vocabulary: canonical id -> surface forms (English + Chinese)
# ---------------------------------------------------------------------------
VOCAB: dict[str, dict[str, tuple[str, ...]]] = {
    "colors": {
        "red": ("red", "crimson", "scarlet", "cerise", "reddish", "大红", "红色", "朱红", "鲜红", "火红"),
        "crimson": ("crimson", "深红", "暗红"),
        "maroon": ("maroon", "burgundy", "wine red", "酒红", "枣红", "紫红"),
        "pink": ("pink", "rose", "rosy", "粉色", "粉红", "桃红", "玫瑰红"),
        "magenta": ("magenta", "fuchsia", "洋红", "品红"),
        "orange": ("orange", "tangerine", "橙色", "橘色", "橘黄", "橙黄"),
        "amber": ("amber", "琥珀色"),
        "yellow": ("yellow", "citrine", "黄色", "明黄", "鹅黄", "姜黄"),
        "gold": ("gold", "golden", "gilded", "金色", "金黄", "鎏金"),
        "beige": ("beige", "cream", "ivory", "off-white", "米色", "米白", "米黄", "奶油色", "牙白"),
        "brown": ("brown", "tan", "khaki", "chocolate", "coffee", "棕色", "褐色", "咖啡色", "驼色", "茶色"),
        "green": ("green", "emerald", "olive", "jade green", "绿色", "翠绿", "墨绿", "草绿", "碧绿", "青绿"),
        "teal": ("teal", "蓝绿", "青绿", "孔雀绿"),
        "cyan": ("cyan", "turquoise", "aqua", "青色", "湖蓝", "松石绿"),
        "blue": ("blue", "navy", "azure", "indigo", "cobalt blue", "cobalt", "sky blue", "royal blue", "sapphire", "蓝色", "藏青", "藏蓝", "宝蓝", "天蓝", "深蓝", "浅蓝", "海军蓝", "靛蓝", "石青"),
        "purple": ("purple", "violet", "lavender", "plum", "紫色", "紫罗兰", "淡紫", "深紫", "绛紫"),
        "white": ("white", "snow white", "白色", "雪白", "瓷白", "银白", "本白"),
        "black": ("black", "jet black", "黑色", "墨黑", "玄色", "乌黑"),
        "grey": ("grey", "gray", "silver grey", "灰色", "银灰", "青灰", "烟灰"),
        "silver": ("silver", "silvery", "银色", "银灰"),
        "multicolor": ("multicolor", "multicolour", "multi-color", "multi-coloured", "colorful", "colourful", "多彩", "五颜六色", "彩色", "撞色"),
        "red and white": ("red and white", "红白"),
    },
    "materials": {
        "cotton": ("cotton", "cotton fabric", "棉", "棉布", "纯棉"),
        "silk": ("silk", "silken", "satin", "丝绸", "蚕丝", "缎", "锦缎", "绫罗"),
        "linen": ("linen", "flax", "麻", "亚麻", "苎麻"),
        "wool": ("wool", "woolen", "woollen", "cashmere", "羊毛", "羊绒", "毛呢", "呢绒"),
        "leather": ("leather", "hide", "皮革", "真皮", "牛皮", "羊皮"),
        "fur": ("fur", "furry", "毛皮", "裘皮", "皮草"),
        "wood": ("wood", "wooden", "timber", "木", "木质", "木头", "红木", "楠木", "杉木"),
        "bamboo": ("bamboo", "竹", "竹制", "竹编"),
        "rattan": ("rattan", "藤", "藤编", "藤条"),
        "ceramic": ("ceramic", "ceramics", "陶", "陶瓷", "陶制"),
        "porcelain": ("porcelain", "china", "瓷", "瓷器", "青花瓷", "白瓷"),
        "clay": ("clay", "terracotta", "earthenware", "陶土", "红陶", "泥"),
        "glass": ("glass", "glassware", "玻璃", "琉璃"),
        "metal": ("metal", "metallic", "金属", "五金"),
        "gold": ("gold", "golden", "gold leaf", "gilt", "金", "黄金", "鎏金", "金箔"),
        "silver": ("silver", "silverware", "银", "白银", "银器"),
        "brass": ("brass", "黄铜", "铜"),
        "bronze": ("bronze", "青铜", "铜"),
        "copper": ("copper", "紫铜", "红铜"),
        "iron": ("iron", "wrought iron", "铁", "铁器", "铸铁"),
        "steel": ("steel", "钢", "不锈钢"),
        "jade": ("jade", "jadeite", "nephrite", "玉", "玉石", "翡翠", "白玉", "青玉"),
        "stone": ("stone", "stonemasonry", "石", "石头", "青石", "大理石"),
        "paper": ("paper", "纸质", "纸"),
        "fabric": ("fabric", "textile", "cloth", "布料", "织物", "布匹", "面料"),
        "lace": ("lace", "蕾丝", "花边"),
        "velvet": ("velvet", "天鹅绒", "丝绒"),
        "denim": ("denim", "牛仔布"),
        "plastic": ("plastic", "塑料", "树脂"),
        "lacquer": ("lacquer", "lacquered", "大漆", "漆器", "漆"),
    },
    "patterns": {
        "stripe": ("stripe", "striped", "stripes", "条纹", "竖条", "横条"),
        "plaid": ("plaid", "tartan", "格纹", "苏格兰格"),
        "check": ("check", "checked", "checker", "checkerboard", "方格", "棋盘格", "格子"),
        "dot": ("dot", "polka dot", "dotted", "圆点", "波点"),
        "floral": ("floral", "flower", "flowery", "花卉", "花朵", "碎花", "花纹"),
        "geometric": ("geometric", "geometry", "几何", "几何纹"),
        "diamond": ("diamond", "rhombus", "菱形", "菱格"),
        "triangle": ("triangle", "triangular", "三角", "三角形"),
        "zigzag": ("zigzag", "chevron", "波浪纹", "人字纹", "折线"),
        "wave": ("wave", "wavy", "water wave", "波浪", "水波", "海水纹"),
        "cloud": ("cloud", "cloud pattern", "云纹", "祥云", "云头"),
        "dragon": ("dragon", "dragon pattern", "龙纹", "龙"),
        "phoenix": ("phoenix", "凤纹", "凤凰"),
        "bat": ("bat pattern", "蝠纹", "蝙蝠纹"),
        "flame": ("flame", "火焰纹", "火纹"),
        "scroll": ("scroll", "scrollwork", "卷草", "缠枝", "卷草纹", "回纹"),
        "lattice": ("lattice", "grid", "网格", "格纹", "窗格"),
        "spiral": ("spiral", "涡纹", "螺旋"),
        "paisley": ("paisley", "佩斯利", "火腿纹"),
        "batik": ("batik", "蜡染"),
        "ikat": ("ikat", "扎染"),
        "embroidery": ("embroidery", "embroidered", "刺绣", "绣花"),
        "brocade": ("brocade", "织锦", "锦"),
        "landscape": ("landscape", "山水", "山水纹"),
        "calligraphy": ("calligraphy", "书法", "文字纹"),
        "plain": ("plain", "solid color", "solid colour", "纯色", "素色", "无图案"),
    },
    "textures": {
        "smooth": ("smooth", "glossy", "polished", "光滑", "平滑", "光洁"),
        "coarse": ("coarse", "rough", "粗糙", "粗砺"),
        "woven": ("woven", "weave", "braided", "编织", "织纹", "编结"),
        "knit": ("knit", "knitted", "knitting", "针织", "毛线"),
        "embroidered": ("embroidered", "embroidery", "刺绣", "绣"),
        "embossed": ("embossed", "relief", "carved", "浮雕", "雕花", "雕刻"),
        "matte": ("matte", "matt", "哑光", "磨砂"),
        "shiny": ("shiny", "gloss", "lustrous", "光泽", "亮面"),
        "fuzzy": ("fuzzy", "fluffy", "hairy", "毛绒", "绒毛", "毛茸茸"),
        "silky": ("silky", "silky smooth", "丝滑", "柔滑"),
        "velvet": ("velvet", "velvety", "天鹅绒", "丝绒"),
        "papery": ("papery", "纸质", "薄脆"),
    },
    "components": {
        "sleeve": ("sleeve", "sleeves", "袖", "袖子", "长袖", "短袖"),
        "collar": ("collar", "neckline", "领", "领子", "领口", "立领", "翻领"),
        "hem": ("hem", "下摆", "衣摆", "裙摆"),
        "cuff": ("cuff", "袖口"),
        "button": ("button", "buttons", "扣", "纽扣", "盘扣", "衣扣"),
        "zipper": ("zipper", "zip", "拉链"),
        "pocket": ("pocket", "口袋", "衣袋"),
        "strap": ("strap", "shoulder strap", "带子", "背带", "肩带"),
        "handle": ("handle", "grip", "柄", "把手", "提手"),
        "lid": ("lid", "cover", "盖", "盖子", "盖顶"),
        "rim": ("rim", "mouth", "沿", "口沿", "边沿"),
        "base": ("base", "foot", "底", "底部", "圈足", "底座"),
        "spout": ("spout", "壶嘴", "流口"),
        "body": ("body", "vessel body", "身", "器身", "壶身", "瓶身"),
        "shoulder": ("shoulder", "肩", "肩部"),
        "waist": ("waist", "腰", "腰部", "束腰"),
        "sash": ("sash", "belt", "腰带", "束带", "绶带"),
        "bow": ("bow", "knot", "蝴蝶结", "结"),
        "tassel": ("tassel", "fringe", "流苏", "穗子"),
        "fringe": ("fringe", "流苏", "须边"),
        "lapel": ("lapel", "翻领", "驳领"),
        "pleat": ("pleat", "pleated", "褶", "褶裥", "百褶"),
        "panel": ("panel", "片", "裙片", "衣片"),
        "trim": ("trim", "trimming", "饰边", "滚边", "镶边"),
    },
    "shapes": {
        "round": ("round", "circular", "circle", "圆形", "圆", "浑圆"),
        "square": ("square", "rectangular", "方形", "方", "长方形"),
        "oval": ("oval", "elliptical", "椭圆", "椭圆形"),
        "cylindrical": ("cylindrical", "cylinder", "柱状", "圆筒", "筒形"),
        "conical": ("conical", "cone", "锥形", "锥状"),
        "triangular": ("triangular", "triangle", "三角形"),
        "diamond": ("diamond", "rhombus", "菱形"),
        "tapered": ("tapered", "narrow", "收腰", "上宽下窄", "束腰形"),
        "curved": ("curved", "curvy", "弧形", "弯曲", "曲线"),
        "flat": ("flat", "扁平", "平"),
        "long": ("long", "elongated", "长形", "修长"),
        "wide": ("wide", "broad", "宽", "宽大"),
        "heart": ("heart", "心形"),
        "fan": ("fan", "fan-shaped", "扇形"),
        "lotus": ("lotus", "莲", "莲花"),
    },
    "spatial": {
        "left": ("left", "left-hand", "on the left", "左", "左边", "左侧"),
        "right": ("right", "right-hand", "on the right", "右", "右边", "右侧"),
        "front": ("front", "in front", "ahead", "前", "前面", "前方", "正面"),
        "back": ("back", "behind", "rear", "后", "后面", "后方", "背后"),
        "above": ("above", "over", "on top of", "on top", "上", "上面", "上方", "之上"),
        "below": ("below", "under", "underneath", "beneath", "下", "下面", "下方", "之下"),
        "inside": ("inside", "within", "internal", "里", "里面", "内部", "内"),
        "outside": ("outside", "outer", "外", "外面", "外部", "外侧"),
        "between": ("between", "中间", "之间", "中间位置"),
        "center": ("center", "centre", "middle", "central", "中", "中央", "中间"),
        "beside": ("beside", "next to", "adjacent", "near", "旁边", "附近", "挨着"),
        "around": ("around", "surrounding", "环绕", "周围", "围绕"),
        "top": ("top", "upper", "上部", "顶部", "顶端"),
        "bottom": ("bottom", "lower", "下部", "底部", "底端"),
        "side": ("side", "侧面", "两侧", "一边"),
        "hanging": ("hanging", "hang", "垂挂", "悬挂", "垂下"),
        "holding": ("holding", "holds", "拿", "手持", "握着", "佩戴"),
        "wearing": ("wearing", "wears", "穿", "穿着", "身穿", "戴"),
    },
}

#: allow the observed/expected colour to match through a shared colour family
#: (plan §4.1.2 explicitly accepts "same colour family" variants).
COLOR_FAMILY: dict[str, str] = {
    "crimson": "red",
    "maroon": "red",
    "pink": "red",
    "magenta": "red",
    "cobalt": "blue",
    "navy": "blue",
    "azure": "blue",
    "indigo": "blue",
    "teal": "blue",
    "cyan": "blue",
    "turquoise": "blue",
    "emerald": "green",
    "olive": "green",
    "jade": "green",
    "amber": "yellow",
    "gold": "yellow",
    "beige": "white",
    "cream": "white",
    "ivory": "white",
    "silver": "white",
    "grey": "grey",
    "gray": "grey",
}

DIMENSION_TO_CATEGORY = {
    "color": "colors",
    "colour": "colors",
    "colors": "colors",
    "colours": "colors",
    "material": "materials",
    "materials": "materials",
    "pattern": "patterns",
    "patterns": "patterns",
    "texture": "textures",
    "textures": "textures",
    "component": "components",
    "components": "components",
    "shape": "shapes",
    "shapes": "shapes",
    "spatial": "spatial",
    "relation": "spatial",
    "position": "spatial",
}

CATEGORIES = tuple(VOCAB.keys())

# ---------------------------------------------------------------------------
# Compiled matchers
# ---------------------------------------------------------------------------


def _is_ascii(text: str) -> bool:
    return all(ord(ch) < 128 for ch in text)


class _TermMatcher:
    def __init__(self) -> None:
        self.terms: list[tuple[str, str, re.Pattern[str]]] = []
        for category, table in VOCAB.items():
            for canonical, surfaces in table.items():
                seen: set[str] = set()
                for surface in surfaces:
                    key = surface.strip().lower()
                    if not key or key in seen:
                        continue
                    seen.add(key)
                    if _is_ascii(surface):
                        pat = re.compile(r"(?<![a-z0-9])" + re.escape(surface) + r"(?![a-z0-9])", re.IGNORECASE)
                    else:
                        pat = re.compile(re.escape(surface))
                    self.terms.append((category, canonical, pat))
        # longest surface first so "cobalt blue" is also seen as blue via vocab;
        # extraction accumulates all canonicals, order is only cosmetic.
        self.terms.sort(key=lambda item: len(item[2].pattern), reverse=True)

    def extract(self, text: str) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {category: set() for category in VOCAB}
        if not text or not isinstance(text, str):
            return out
        for category, canonical, pat in self.terms:
            if pat.search(text):
                out[category].add(canonical)
        return out


_TERMS = _TermMatcher()

#: words ignored by the token fallback
_STOPWORDS = {
    "the", "and", "with", "without", "has", "have", "had", "is", "are", "was", "were",
    "this", "that", "these", "those", "its", "it", "of", "on", "in", "at", "to",
    "for", "from", "by", "as", "an", "a", "or", "not", "no", "clearly", "visible",
    "appears", "appear", "looks", "look", "seems", "very", "slightly", "mostly",
    "partly", "mainly", "overall", "colour", "color", "colours", "colors",
    "pattern", "patterns", "material", "materials", "texture", "textures",
    "feature", "features", "instance", "item", "object", "surface", "side",
    "one", "two", "both", "same", "type", "kind", "style", "form", "shape",
    "该", "这", "那", "一个", "一种", "可见", "清晰", "呈现", "具有", "带有",
    "表面", "整体", "上方", "下方", "部分", "比较", "十分", "非常", "似乎",
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]{2,}")


def tokenize(text: str) -> set[str]:
    """Content tokens for the conservative token fallback."""
    if not text:
        return set()
    low = text.lower()
    tokens: set[str] = set()
    for word in re.findall(r"[a-z][a-z\-]{2,}", low):
        word = word.strip("-")
        if word and word not in _STOPWORDS:
            tokens.add(word.rstrip("s") if len(word) > 3 and word.endswith("s") else word)
    for run in _CJK_RE.findall(text):
        if run not in _STOPWORDS:
            tokens.add(run)
    return tokens


# ---------------------------------------------------------------------------
# Observed observation normalization
# ---------------------------------------------------------------------------


@dataclass
class NormalizedObservation:
    facets: dict[str, set[str]] = field(default_factory=lambda: {c: set() for c in VOCAB})
    free_text: str = ""
    evidence: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    def add_facets(self, text: str) -> None:
        extracted = _TERMS.extract(text)
        for category, values in extracted.items():
            self.facets[category].update(values)

    def get(self, category: str) -> set[str]:
        return set(self.facets.get(category, set()))

    @property
    def all_text(self) -> str:
        return " \n ".join(part for part in (self.free_text, self.evidence, _stringify(self.raw)) if part)

    def to_dict(self) -> dict[str, Any]:
        return {
            "colors": sorted(self.facets["colors"]),
            "materials": sorted(self.facets["materials"]),
            "patterns": sorted(self.facets["patterns"]),
            "textures": sorted(self.facets["textures"]),
            "components": sorted(self.facets["components"]),
            "shapes": sorted(self.facets["shapes"]),
            "spatial": sorted(self.facets["spatial"]),
            "free_text": self.free_text,
        }


_OBSERVATION_KEYS = {
    "colors": "colors",
    "colours": "colors",
    "color": "colors",
    "colour": "colors",
    "materials": "materials",
    "material": "materials",
    "patterns": "patterns",
    "pattern": "patterns",
    "textures": "textures",
    "texture": "textures",
    "components": "components",
    "component": "components",
    "parts": "components",
    "shapes": "shapes",
    "shape": "shapes",
    "relations": "spatial",
    "spatial": "spatial",
    "position": "spatial",
}


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, set)):
        return " ; ".join(_stringify(v) for v in value if v is not None)
    if isinstance(value, Mapping):
        return " ; ".join(f"{k}: {_stringify(v)}" for k, v in value.items() if v is not None)
    return str(value)


def normalize_observation(observation: Any) -> NormalizedObservation:
    """Normalize the observer's ``observation`` payload onto the vocabulary."""
    normalized = NormalizedObservation()
    if observation is None:
        return normalized
    if isinstance(observation, str):
        normalized.raw = {"free_text": observation}
        normalized.free_text = observation
        normalized.add_facets(observation)
        return normalized
    if not isinstance(observation, Mapping):
        normalized.raw = {"value": _stringify(observation)}
        normalized.add_facets(_stringify(observation))
        return normalized

    normalized.raw = dict(observation)
    explicit_parts: list[str] = []
    facet_values: list[str] = []
    for key, value in observation.items():
        low = str(key).strip().lower()
        category = _OBSERVATION_KEYS.get(low)
        if category is not None and value is not None:
            text = _stringify(value)
            facet_values.append(text)
            normalized.add_facets(text)
        elif low in {"free_text", "free-text", "description", "notes", "details", "comment"}:
            explicit_parts.append(_stringify(value))

    # Free text: explicit free_text/description, else join the category values
    # so the token fallback still has something to work with.
    if explicit_parts:
        normalized.free_text = " ; ".join(part for part in explicit_parts if part)
    else:
        normalized.free_text = " ; ".join(part for part in facet_values if part)
    # Always extract facets from the free text as well: the observer may put
    # the visible attributes inline ("a red and white batik shirt") instead of
    # filling the per-category lists.
    normalized.add_facets(normalized.free_text)
    return normalized


def normalize_parsed(parsed: Any) -> tuple[NormalizedObservation, str, str]:
    """Return (observation, evidence, visibility) from the raw judge JSON."""
    if not isinstance(parsed, Mapping):
        return NormalizedObservation(), "", ""
    observation = normalize_observation(parsed.get("observation"))
    evidence = _stringify(parsed.get("evidence"))
    visibility = str(parsed.get("visibility") or "").strip().lower()
    normalized_visibility = {
        "high": "high",
        "clear": "high",
        "medium": "medium",
        "partial": "medium",
        "moderate": "medium",
        "low": "low",
        "unjudgeable": "low",
        "unjudgeable-low": "low",
        "obscured": "low",
    }.get(visibility, "")
    return observation, evidence, normalized_visibility


# ---------------------------------------------------------------------------
# Variant handling and matching
# ---------------------------------------------------------------------------

_OR_SPLIT = re.compile(r"\s+or\s+|/|、|或", re.IGNORECASE)


def split_alternatives(variant: str) -> list[str]:
    parts = [part.strip() for part in _OR_SPLIT.split(str(variant)) if part.strip()]
    return parts or [str(variant).strip()]


def variant_facet_sets(variant: str, category: str, mode: str) -> list[set[str]]:
    """Facet requirement groups encoded by one accepted variant string.

    - ``any_of``: "red or blue" contributes two alternative groups.
    - ``all_of``: the whole variant is one conjunctive group ("cobalt blue on
      white" -> {blue, white}).
    """
    text = str(variant or "").strip()
    if not text:
        return []
    if category == "colors" and "red and white" in text.lower():
        # explicit combined-colour phrase: treat as two conjunctive colours
        return [{"red", "white"}]
    parts = split_alternatives(text) if mode == "any_of" else [text]
    groups: list[set[str]] = []
    for part in parts:
        facets = _TERMS.extract(part).get(category, set())
        if facets:
            groups.append(set(facets))
    return groups


def _family(category: str, facet: str) -> str:
    if category == "colors":
        return COLOR_FAMILY.get(facet, facet)
    return facet


def expected_matches(category: str, expected: Iterable[str], observed: set[str]) -> bool:
    """True when every expected facet is covered by the observed facets."""
    expected_set = {facet for facet in expected if facet}
    if not expected_set:
        return False
    observed_set = set(observed)
    observed_families = {_family(category, facet) for facet in observed_set}
    for requirement in expected_set:
        family = _family(category, requirement)
        if not (
            requirement in observed_set
            or requirement in observed_families
            or family in observed_set
            or family in observed_families
        ):
            return False
    return True


@dataclass
class MatchResult:
    verdict: str  # satisfied | not_satisfied | unresolved
    reason: str
    matched_variant: str | None = None
    expected: list[set[str]] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


def _token_fallback(requirement_text: str, observation: NormalizedObservation) -> str | None:
    """Conservative lexical fallback when the vocabulary yields no facets.

    Returns ``satisfied`` / ``not_satisfied`` / ``None`` (cannot decide).
    """
    requirement_tokens = tokenize(requirement_text)
    if not requirement_tokens:
        return None
    observed_text = observation.all_text.lower()
    if not observed_text.strip():
        return None
    hit = sum(1 for token in requirement_tokens if token in observed_text)
    if hit == 0:
        return "not_satisfied"
    if hit == len(requirement_tokens):
        return "satisfied"
    return None


def token_fallback(requirement_text: str, observation: NormalizedObservation) -> str | None:
    """Public wrapper around the conservative lexical fallback."""
    return _token_fallback(requirement_text, observation)


def match_attribute(
    category: str,
    variants: Iterable[str],
    variant_mode: str,
    visual_requirement: str,
    observation: NormalizedObservation,
) -> MatchResult:
    """Match a cultural-feature item against the observed facets."""
    mode = (variant_mode or "any_of").strip().lower()
    if mode not in {"any_of", "all_of"}:
        mode = "any_of"
    observed = observation.get(category)
    observed_any = any(observation.facets.get(cat) for cat in VOCAB)
    free_text = observation.all_text.strip()

    groups: list[tuple[set[str], str]] = []  # (facet group, source text)
    for variant in variants or ():
        for group in variant_facet_sets(variant, category, mode):
            groups.append((group, str(variant)))

    missing: list[str] = []
    if groups:
        matched_any = False
        matched_variant = None
        for group, source in groups:
            if expected_matches(category, group, observed):
                matched_any = True
                matched_variant = source
                if mode == "any_of":
                    break
            else:
                missing.extend(sorted(group - observed))
        if mode == "any_of":
            if matched_any:
                return MatchResult("satisfied", "variant_matched", matched_variant, [g for g, _ in groups])
            if not observed and not free_text:
                return MatchResult("unresolved", "insufficient_observation", None, [g for g, _ in groups])
            if not observed_any and free_text:
                # observer described the instance but none of the tested
                # attributes appear in the vocabulary / free text
                return MatchResult("not_satisfied", "attribute_not_observed", None, [g for g, _ in groups])
            return MatchResult(
                "not_satisfied",
                "facets_mismatch",
                None,
                [g for g, _ in groups],
                sorted(set(missing)),
            )
        # all_of: every group must match
        if all(expected_matches(category, group, observed) for group, _ in groups):
            return MatchResult("satisfied", "all_variants_matched", None, [g for g, _ in groups])
        if not observed and not free_text:
            return MatchResult("unresolved", "insufficient_observation", None, [g for g, _ in groups])
        return MatchResult(
            "not_satisfied",
            "facets_mismatch",
            None,
            [g for g, _ in groups],
            sorted(set(missing)),
        )

    # No usable variant facets: fall back to the private visual requirement.
    requirement_groups = variant_facet_sets_text(visual_requirement, category)
    if requirement_groups:
        if any(expected_matches(category, group, observed) for group in requirement_groups):
            return MatchResult("satisfied", "requirement_matched", None, requirement_groups)
        if not observed and not free_text:
            return MatchResult("unresolved", "insufficient_observation", None, requirement_groups)
        if not observed_any and free_text:
            return MatchResult("not_satisfied", "attribute_not_observed", None, requirement_groups)
        return MatchResult("not_satisfied", "facets_mismatch", None, requirement_groups)

    fallback = _token_fallback(visual_requirement, observation)
    if fallback == "satisfied":
        return MatchResult("satisfied", "token_fallback_matched", None, [])
    if fallback == "not_satisfied":
        return MatchResult("not_satisfied", "token_fallback_mismatch", None, [])
    return MatchResult("unresolved", "no_scoring_rule", None, [])


def variant_facet_sets_text(text: str, category: str) -> list[set[str]]:
    """Facet groups for a plain requirement sentence."""
    if not text:
        return []
    groups = split_alternatives(text)
    out: list[set[str]] = []
    for part in groups:
        facets = _TERMS.extract(part).get(category, set())
        if facets:
            out.append(set(facets))
    return out


def match_relation(
    variants: Iterable[str],
    visual_requirement: str,
    observation: NormalizedObservation,
) -> MatchResult:
    """Match a relation item against spatial facets / free text."""
    observed = observation.get("spatial")
    groups: list[tuple[set[str], str]] = []
    for variant in variants or ():
        for group in variant_facet_sets(variant, "spatial", "any_of"):
            groups.append((group, str(variant)))
    if not groups:
        for group in variant_facet_sets_text(visual_requirement, "spatial"):
            groups.append((group, visual_requirement))
    if groups:
        for group, source in groups:
            if expected_matches("spatial", group, observed):
                return MatchResult("satisfied", "relation_matched", source, [g for g, _ in groups])
        if not observed and not observation.all_text.strip():
            return MatchResult("unresolved", "insufficient_observation", None, [g for g, _ in groups])
        return MatchResult("not_satisfied", "relation_mismatch", None, [g for g, _ in groups])
    fallback = _token_fallback(visual_requirement, observation)
    if fallback == "satisfied":
        return MatchResult("satisfied", "relation_token_fallback_matched", None, [])
    if fallback == "not_satisfied":
        return MatchResult("not_satisfied", "relation_token_fallback_mismatch", None, [])
    return MatchResult("unresolved", "no_scoring_rule", None, [])
