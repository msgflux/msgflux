"""Provider groups and selectable model rows for the catalog picker."""

from msgflux.tui.dialogs.choice_picker import ChoicePicker
from msgflux.utils.validation import validate_model_path


class AccountPicker(ChoicePicker):
    def __init__(self, catalog, active, handler):
        self.providers = catalog.providers_by_account or {}
        super().__init__(
            "Model · Select account",
            [(account, account) for account in catalog.accounts],
            handler,
            command="/model",
        )
        if active in catalog.accounts:
            self.index = catalog.accounts.index(active)


class ModelPicker(ChoicePicker):
    def __init__(self, catalog, handler):
        self.models = {
            f"{provider.id}/{model.id}": (provider.id, model.id, model.name)
            for provider in catalog.providers
            for model in provider.models
        }
        self.providers = {provider.id for provider in catalog.providers}
        choices = [
            (f"{path} {name}", path) for path, (_, _, name) in self.models.items()
        ]
        super().__init__(
            f"Model · {catalog.account_name}",
            choices,
            handler,
            command="/model",
            typed_choice=self.manual_choice,
        )

    def manual_choice(self, query):
        if query not in self.models and query.partition("/")[0] in self.providers:
            try:
                validate_model_path(query)
            except ValueError:
                pass
            else:
                return f"Use {query}", query
        return "Enter a model ID manually…", None

    def filter(self, query):
        super().filter(query)
        self.rows = []
        self.positions = []
        group = None
        for index, (label, path) in enumerate(self.matches):
            if path in self.models:
                provider, model_id, name = self.models[path]
                if provider != group:
                    group = provider
                    self.rows.append((None, group, ""))
                detail = name if name.casefold() != model_id.casefold() else ""
                row = (index, model_id, detail)
            else:
                row = (index, label, "")
            self.positions.append(len(self.rows))
            self.rows.append(row)

    def visible_rows(self, capacity):
        selected_row = self.positions[self.index]
        start = max(0, selected_row - capacity + 1)
        rows = self.rows[start : start + capacity]
        # Keep the provider visible when the viewport begins inside a group.
        index = rows[0][0]
        if capacity > 1 and start and index is not None:
            model = self.models.get(self.matches[index][1])
            if model is not None:
                return [(None, model[0], ""), *rows[1:]]
        return rows
