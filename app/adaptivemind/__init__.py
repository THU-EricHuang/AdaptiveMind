"""AdaptiveMind: an agent memory system organized around *access mode*.

Core thesis
-----------
Existing memory systems treat every memory as "a thing to be retrieved" and
optimize retrieval accuracy over one uniform store. But memory's real job is to
*shape behavior*, and retrieval is the slowest, most expensive way to do that.

AdaptiveMind makes **access mode** the primary design variable: each memory is
placed on an automation gradient that runs from "searched every time" to
"always-on / fires without retrieval" to "compiled into behavior". Facts stay on
the manual end; recurring procedures are compiled into skills that fire without
any retrieval at all.
"""

__version__ = "0.1.0"
