from dataclasses import dataclass


@dataclass
class Chunk:
    index: int
    page: int
    text: str


@dataclass
class Claim:
    claim_text: str
    claim_type: str
    strength_as_stated: str
    quote: str
