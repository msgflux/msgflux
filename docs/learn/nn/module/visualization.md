# Visualization

## ✦₊⁺ Overview

Generate a Mermaid diagram of any module with `module.plot()`. Useful for inspecting the structure of composed pipelines.

```python
module.plot()  # Displays a flow diagram
```

!!! warning
    Flow visualization is **experimental** and may be incomplete for complex conditionals.

## 1. **Example: Complete Module**

```python
import msgflux as mf
import msgflux.nn as nn
from msgflux.dsl.inline import Inline

class QAWorkflow(nn.Module):
    """A question-answering workflow with retrieval."""

    def __init__(self):
        super().__init__()

        # Models
        chat_model = mf.Model.chat_completion("openai/gpt-4.1-mini")

        # Sub-modules
        self.retriever = nn.Searcher(
            "wikipedia",
            message_fields={"query": "query"},
            response_mode="outputs.context:",
        )
        self.agent = nn.Agent(
            "qa-agent",
            chat_model,
            system_prompt="Answer questions using the provided context.",
            message_fields={
                "task": {
                    "question": "query",
                    "context": "outputs.context",
                }
            },
            templates={
                "task": "Context:\n{{ context }}\n\nQuestion: {{ question }}"
            },
            response_mode="outputs.answer:",
        )

        # Components for inline DSL
        self.components = nn.ModuleDict({
            "retrieve": self.retriever,
            "answer": self.agent
        })

        # Workflow definition
        self.flux = nn.Parameter("retrieve -> answer", "workflow")
        self.pipe = Inline(self.flux, self.components)

    def forward(self, question: str) -> str:
        state = self.pipe({"query": question})
        return state["outputs"]["answer"]

    async def aforward(self, question: str) -> str:
        state = await self.pipe.acall({"query": question})
        return state["outputs"]["answer"]

# Use it
qa = QAWorkflow()
answer = qa("What is quantum entanglement?")
print(answer)

# Save state
mf.save(qa.state_dict(), "qa_workflow.toml")
```
