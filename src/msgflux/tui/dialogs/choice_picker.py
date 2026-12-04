"""Filtered selection of labeled actions in the terminal."""


class ChoicePicker:
    directory = None

    def __init__(
        self, title, choices, handler, *, command, typed_choice=None, hint=None
    ):
        self.title = title
        self.choices = tuple(choices)
        self.handler = handler
        self.command = command
        self.typed_choice = typed_choice
        self.hint = hint
        self.filter("")

    @property
    def selected(self):
        return self.matches[self.index] if self.matches else None

    def filter(self, query):
        self.query = query
        needle = query.casefold()
        self.matches = tuple(
            choice for choice in self.choices if needle in choice[0].casefold()
        )
        if (
            self.typed_choice is not None
            and (choice := self.typed_choice(query)) is not None
        ):
            self.matches += (choice,)
        self.index = 0

    def move(self, amount):
        self.index = max(0, min(self.index + amount, len(self.matches) - 1))
