from pydantic import BaseModel
from datetime import datetime
from typing import List, Optional

class LogBase(BaseModel):
    role: str
    content: str
    timestamp: datetime

class LogCreate(LogBase):
    pass

class Log(LogBase):
    id: int
    session_id: str

    class Config:
        from_attributes = True

class SessionBase(BaseModel):
    client_id: Optional[str] = None

class SessionCreate(SessionBase):
    pass

class Session(SessionBase):
    id: str
    start_time: datetime
    end_time: Optional[datetime] = None
    logs: List[Log] = []

    class Config:
        from_attributes = True
