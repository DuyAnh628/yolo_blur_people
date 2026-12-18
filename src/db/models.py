from sqlalchemy import Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from db.database import Base


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    status: Mapped[str] = mapped_column(String, nullable=False)
    input_path: Mapped[str] = mapped_column(Text, nullable=False)
    faces_dir: Mapped[str] = mapped_column(Text, nullable=False)
    output_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    frames_done: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(String, nullable=False)
    updated_at: Mapped[str] = mapped_column(String, nullable=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "status": self.status,
            "input_path": self.input_path,
            "faces_dir": self.faces_dir,
            "output_path": self.output_path,
            "frames_done": self.frames_done,
            "total_frames": self.total_frames,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
