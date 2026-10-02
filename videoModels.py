import json
from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from pathlib import Path

from typing import Optional
from scenedetect import FrameTimecode


### Timestamp Class ###

@dataclass
class Timestamp:
    date: datetime
    frame: Optional[int] = None

### Segment Class ###

@dataclass
class Segment:
    segment_path: Path # path to the segment file
    tape_id: str # corresponds to the tape from which the segement was derived
    segment_index: int # position within the tape
    start_sec: float # start time (seconds)
    end_sec: float # end time (seconds)

    # Derived from timestamp extraction
    timestamp: Optional[Timestamp] = None

    @property
    def segment_id(self) -> str:
        return f"{self.tape_id}_segment{self.segment_index:02d}"

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec

    def to_scene(self, frames_per_second: float) -> tuple[FrameTimecode, FrameTimecode]:
        return (FrameTimecode(self.start_sec, fps=frames_per_second),
                FrameTimecode(self.end_sec, fps=frames_per_second))
    
### Digitized Tape Class ###

@dataclass
class Tape:
    tape_path: Path
    tape_id: str
    frames_per_second: Optional[float] = 29.97
    width: Optional[int] = None
    height: Optional[int] = None
    timestamp_crop: Optional[tuple[int, int, int, int]] = None # (x, y, w, h) pixel box for burned-in timestamp

    segments: list[Segment] = field(default_factory=list) # sub-video segments in the tape

    def add_segment(self, segment_path: str, start_sec: float, end_sec: float) -> Segment:
        seg = Segment(segment_path=Path(segment_path), tape_id=self.tape_id, segment_index=len(self.segments), start_sec=start_sec, end_sec=end_sec)
        self.segments.append(seg)
        return seg

    def add_segment_with_timestamp(self, segment_path: str, segment_index: int, start_sec: float, end_sec: float, timestamp: Timestamp):
        seg = Segment(segment_path=Path(segment_path), 
                      tape_id=self.tape_id, 
                      segment_index=segment_index, 
                      start_sec=start_sec, 
                      end_sec=end_sec,
                      timestamp=timestamp)
        self.segments.append(seg)
        return seg

    def timestamps(self) -> list[Timestamp]:
        return sorted((s.timestamp for s in self.segments if s.timestamp),
                      key=lambda t: t.frame)
    # Create JSON - one per digitized tape

    def convert_to_dict(self):
        tape_dict = asdict(self)
        tape_dict["tape_path"] = str(self.tape_path) # convert Path type to string for JSON
        for seg in tape_dict["segments"]:
            seg["segment_path"] = str(seg["segment_path"])
            if seg["timestamp"]:
                seg["timestamp"]["date"] = seg["timestamp"]["date"].isoformat() # covert datetime type to string for JSON
        return tape_dict

    def save_to_json(self, json_path:Path):
        json_path.write_text(json.dumps(self.convert_to_dict(), indent=2))

    def scene_list(self) -> list[tuple[FrameTimecode, FrameTimecode]]:
        return[seg.to_scene(self.frames_per_second) for seg in self.segments]
    
    @classmethod
    def load_tape(cls, json_path: Path) -> "Tape":
        tape_dict = json.loads(json_path.read_text())
        segs = []
        for s in tape_dict.pop("segments"):
            s["segment_path"] = Path(s["segment_path"])
            if s.get("timestamp"):
                s["timestamp"] = Timestamp(
                    frame=s["timestamp"]["frame"],
                    date=datetime.fromisoformat(s["timestamp"]["date"]))
            segs.append(Segment(**s))
        tape_dict["tape_path"] = Path(tape_dict["tape_path"])
        if tape_dict.get("timestamp_crop"):
            tape_dict["timestamp_crop"] = tuple(tape_dict["timestamp_crop"])
        return cls(**tape_dict, segments=segs)