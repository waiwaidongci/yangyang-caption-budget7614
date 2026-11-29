"""Input contract for 字幕质检字段预算."""
from pydantic import BaseModel, ConfigDict, Field


SLUG = 'yangyang-caption-budget'
TITLE = '字幕质检字段预算'
METHOD = '互信息与冗余约束'
TEAM = '弦页无障碍字幕供应组'
WORKFLOW = '长视频抽检可用的渲染检测字段有限，先找对人工退修标签信息量高且重复性低的字段。'
DOWNSTREAM = '给下一轮抽检调度交接保留字段、排序和被压掉的相关字段。'
RESOURCE = 'caption-audits'
SAMPLE_FILE = 'caption-audit-r3.csv'
MIN_ROWS = 35


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    lead_ms: float = Field(ge=-1500, le=1500)
    overlap_ratio: float = Field(ge=0, le=1)
    speech_rate: float = Field(ge=0, le=22)
    glyph_density: float = Field(ge=0, le=28)
    gap_ms: float = Field(ge=0, le=2500)
    needs_recut: int = Field(ge=0, le=1)


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    feature_budget: int = Field(3, ge=1, le=5)


def normalize(rows):
    identifiers = {row["id"] for row in rows}
    if len(identifiers) != len(rows):
        raise ValueError("Observation IDs must be unique within a batch.")
    return rows
