"""Wire models for docs/outboard_api_v1.md, plus the provenance ceiling rules.

Field names and shapes follow the API document exactly. Responses may carry
extra fields (additive changes only); requests ignore unknown metadata keys so
newer clients keep working against this server.
"""

from __future__ import annotations

from typing import Literal, Mapping

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

API_VERSION = "v1"

Provenance = Literal["measured", "estimated", "interpreted", "simulated", "unavailable"]
JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
OutputKind = Literal["outboard_scene", "diorama_usdz", "comparison_mp4"]

ACTIVE_STATUSES = ("queued", "running")
TERMINAL_STATUSES = ("succeeded", "failed", "cancelled")

PROVENANCE_FIELDS = ("imu", "lidar", "pose_3d", "turns", "coaching", "per_ski_force")

# Higher rank = stronger claim about the data. A result may sit at or below the
# ceiling its inputs allow, never above it.
PROVENANCE_RANK: dict[str, int] = {
    "unavailable": 0,
    "simulated": 1,
    "interpreted": 2,
    "estimated": 3,
    "measured": 4,
}


# clip_id and preset names are passed to the engine on its command line, so
# they are restricted to characters that cannot be read as options or paths.
ClipId = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")]
CameraPreset = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_]{0,31}$")]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    api_version: str = API_VERSION
    engine: str = "turnpro-companion"
    engine_version: str
    device: str
    gemx_available: bool
    soma_available: bool
    queue_depth: int = Field(ge=0)
    # Additive: which runner backend is serving jobs.
    runner: str


class JobMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")

    clip_id: ClipId | None = None
    requested_outputs: list[OutputKind] = Field(
        default_factory=lambda: ["outboard_scene", "diorama_usdz"], min_length=1, max_length=8
    )
    camera_presets: list[CameraPreset] = Field(default_factory=list, max_length=16)
    include_audio: bool = False
    skier_level: str | None = Field(default=None, max_length=64)
    client_version: str | None = Field(default=None, max_length=128)


class JobCreateResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at: str
    poll_url: str


class ProvenanceSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    imu: Provenance
    lidar: Provenance
    pose_3d: Provenance
    turns: Provenance
    coaching: Provenance
    per_ski_force: Provenance


class ArtifactDescriptor(BaseModel):
    name: str
    kind: OutputKind
    content_type: str
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    url: str


class JobStatusResponse(BaseModel):
    job_id: str
    clip_id: str | None
    status: JobStatus
    stage: str
    progress: float = Field(ge=0.0, le=1.0)
    created_at: str
    started_at: str | None
    finished_at: str | None
    error: str | None
    provenance: ProvenanceSummary | None
    artifacts: list[ArtifactDescriptor]


def provenance_ceiling(inputs: Mapping[str, bool]) -> dict[str, str]:
    """Strongest provenance each field may claim, given which inputs arrived.

    `inputs` maps upload field names (imu_bundle, lidar_dem, boxes) to whether
    they were supplied. API v1 has no foot-force input, so per_ski_force is
    always capped at unavailable.
    """
    has_imu = bool(inputs.get("imu_bundle"))
    has_lidar = bool(inputs.get("lidar_dem"))
    return {
        "imu": "measured" if has_imu else "unavailable",
        # Without an uploaded tile the worker can only fetch USGS 3DEP if the
        # IMU bundle carried GPS.
        "lidar": "measured" if (has_lidar or has_imu) else "unavailable",
        "pose_3d": "estimated",
        "turns": "measured" if has_imu else "estimated",
        "coaching": "interpreted",
        "per_ski_force": "unavailable",
    }


def provenance_violations(
    claimed: Mapping[str, str], ceiling: Mapping[str, str]
) -> list[str]:
    """List fields where `claimed` is stronger than `ceiling` (an upgrade).

    Keys this server does not know have no ceiling it can justify, so they
    may only say `unavailable` until the ceiling table learns them.
    """
    problems = []
    for name in (*PROVENANCE_FIELDS, *sorted(set(claimed) - set(PROVENANCE_FIELDS))):
        got = claimed.get(name)
        cap = ceiling.get(name, "unavailable")
        if not isinstance(got, str) or got not in PROVENANCE_RANK:
            problems.append(f"{name}={got!r} is not a provenance state")
        elif PROVENANCE_RANK[got] > PROVENANCE_RANK[cap]:
            problems.append(f"{name}={got} exceeds {cap} allowed by the job inputs")
    return problems
