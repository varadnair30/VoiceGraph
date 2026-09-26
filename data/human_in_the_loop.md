# Human in the Loop in LangGraph

Human-in-the-loop means pausing an agent so a person can approve, reject, or
edit its next action. LangGraph implements this with the interrupt() function.
When a node calls interrupt(), the graph stops executing and persists its
state to the checkpointer. The payload passed to interrupt() is surfaced to
the caller, typically as a proposal describing what the agent wants to do.

Execution resumes with a Command containing the human's decision, passed as
Command(resume=...). The interrupted node then re-runs from the beginning,
and the resume value is returned by the interrupt() call inside the node.
Because state is checkpointed, the pause is durable: the process can exit
between the interrupt and the resume, and the graph still continues correctly
from the same thread.

A common pattern is a human gate before an expensive or risky action, such as
searching the web, sending an email, or modifying a database. The agent
proposes, the human decides, and the graph routes based on the decision.
This keeps the model from taking consequential actions alone, which is a core
principle of dependable agent design.
