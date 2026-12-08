"""The release's native historical adapter with the continuation protection override."""
from StructureResearch import StructureResearch
from h04_accepted_floor import AcceptedFloorMixin


class AcceptedResearch(AcceptedFloorMixin, StructureResearch):
    pass
