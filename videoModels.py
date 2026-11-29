import json
from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from pathlib import Path

from typing import Optional
from scenedetect import FrameTimecode

SEGMENT_KEY_ORDER = [
    "segment_id",
    "segment_path",
    "tape_id",
    "segment_index",
    "start_sec",
    "end_sec",
    "duration_sec",
    "timestamp",
    "people",
]

### Person Class ###

@dataclass
class Person:
    name: str
    age: int
    source: Optional[str] = None

### People Class ###

@dataclass
class People:
    persons: list[Person] = field(default_factory=list)
    number_people: Optional[int] = None

    def add_person(self, person_name: str, person_age: int):
        person = Person(name=person_name, age=person_age)
        self.persons.append(person)
        return person

### Timestamp Class ###

@dataclass
class Timestamp:
    date: date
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

    # People
    people: Optional[People] = None

    @property
    def segment_id(self) -> str:
        return f"{self.tape_id}-Segment-{self.segment_index:03d}"

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec

    def to_scene(self, frames_per_second: float) -> tuple[FrameTimecode, FrameTimecode]:
        return (FrameTimecode(self.start_sec, fps=frames_per_second),
                FrameTimecode(self.end_sec, fps=frames_per_second))

    def add_people(self, people: People):
        self.people = people
    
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
        seg = Segment(segment_path=Path(segment_path), segment_index=len(self.segments), tape_id=self.tape_id, start_sec=start_sec, end_sec=end_sec)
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

        ordered_segments = []
        for seg_obj, seg in zip(self.segments, tape_dict["segments"]):
            seg["segment_path"] = str(seg["segment_path"])
            seg["segment_id"] = seg_obj.segment_id
            seg["duration_sec"] = round(seg_obj.duration_sec, 2)
            seg["start_sec"] = round(seg["start_sec"], 2)
            seg["end_sec"] = round(seg["end_sec"], 2)

            if seg["timestamp"]:
                seg["timestamp"]["date"] = seg["timestamp"]["date"].isoformat() # covert datetime type to string for JSON

            # Order the segments in keys for the JSON
            ordered = {key: seg[key] for key in SEGMENT_KEY_ORDER if key in seg}
            ordered_segments.append(ordered)

        return tape_dict

    def save_to_json(self, json_path:Path):
        json_path.write_text(json.dumps(self.convert_to_dict(), indent=2))

    def scene_list(self) -> list[tuple[FrameTimecode, FrameTimecode]]:
        return[seg.to_scene(self.frames_per_second) for seg in self.segments]

    def get_segment_by_id(self, seg_id: int):
        return next((seg for seg in self.segments if seg.segment_id == seg_id), None) 
    
    @classmethod
    def load_tape(cls, json_path: Path) -> "Tape":
        tape_dict = json.loads(json_path.read_text())
        segs = []
        for s in tape_dict.pop("segments", []):
            s.pop("segment_id", None)
            s.pop("duration_sec", None)
            s["segment_path"] = Path(s["segment_path"])
            
            if s.get("timestamp"):
                ts = s["timestamp"]
                s["timestamp"] = Timestamp(
                    date=datetime.fromisoformat(ts["date"]).date() if ts.get("date") else None,
                    frame = ts.get("frame"))

            if s.get("people"):
                ppl = s["people"]
                s["people"] = People(
                    persons=[Person(**person) for person in ppl.get("persons", [])],
                    number_people=ppl.get("number_people"))

            segs.append(Segment(**s))
            
        tape_dict["tape_path"] = Path(tape_dict["tape_path"])
        if tape_dict.get("timestamp_crop"):
            tape_dict["timestamp_crop"] = tuple(tape_dict["timestamp_crop"])
        
        return cls(**tape_dict, segments=segs)