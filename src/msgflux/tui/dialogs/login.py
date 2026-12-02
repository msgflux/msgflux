"""State and input for the account and provider login dialog."""

from collections import deque
from re import search

from termflow.ansi import visible

from msgflux.utils.validation import is_valid_account_name


class LoginDialog:
    def __init__(self, accounts, providers, account, provider_hint):
        self.accounts = accounts
        self.account_names = tuple(
            dict.fromkeys(("default", *filter(is_valid_account_name, accounts.list())))
        )
        self.providers = dict(sorted(providers.items()))
        self.provider_hint = provider_hint
        self.account = account
        self.provider = None
        self.busy = False
        self.output = deque(maxlen=12)
        self.url = None
        self._secret = ""
        self._select_account()

    @property
    def selected(self):
        return self.choices[self.index] if self.choices else None

    @property
    def mask(self):
        return "•" * min(len(self._secret), 32)

    def label(self, choice):
        if self.step == "account":
            return choice if choice in self.account_names else f"Create {choice}"
        method = "API key" if self.providers[choice].method == "api_key" else "OAuth"
        return f"{choice}  ·  {method}"

    def _select_account(self):
        self.step = "account"
        self.filter("" if self.account in self.account_names else self.account)
        if self.account in self.choices:
            self.index = self.choices.index(self.account)

    def _select_provider(self, provider):
        self.step = "provider"
        self.filter("")
        if provider in self.choices:
            self.index = self.choices.index(provider)

    def filter(self, query):
        self.query = query
        self.error = ""
        self.index = 0
        needle = query.casefold()
        account_step = self.step == "account"
        choices = self.account_names if account_step else self.providers
        self.choices = tuple(item for item in choices if needle in item.casefold())
        if account_step and query not in choices and is_valid_account_name(query):
            self.choices += (query,)
        if query in self.choices:
            self.index = self.choices.index(query)

    def move(self, amount):
        self.index = max(0, min(self.index + amount, len(self.choices) - 1))

    def edit(self, key, data):
        secret = self.step == "api_key"
        text = self._secret if secret else self.query
        if key == "backspace":
            text = text[:-1]
        elif key == "paste":
            text += data.strip() if secret else " ".join(data.split())
        elif len(key) == len(data) == 1 and data.isprintable():
            text += data
        else:
            return
        if secret:
            self._secret = text
            self.error = ""
        else:
            self.filter(text)

    def advance(self):
        """Move to the next question or confirm that authentication can begin."""
        self.error = ""
        if self.step == "account":
            if self.selected is None:
                self.error = "Enter a valid account name."
            else:
                self.account = self.selected
                self._select_provider(self.provider_hint)
            return False
        if self.step == "provider":
            if self.selected is None:
                return False
            self.provider = self.providers[self.selected]
            self.step = self.provider.method
            if self.step == "api_key":
                return False
        if self.step == "api_key" and not self._secret.strip():
            self.error = "Enter an API key."
            return False
        self.output.clear()
        self.url = None
        self.busy = True
        return True

    def take_key(self):
        value, self._secret = self._secret.strip(), ""
        return value

    def back(self):
        """Return to the previous question. At the first question, close the dialog."""
        if self.step == "account":
            return False
        self._secret = ""
        if self.step == "provider":
            self._select_account()
        else:
            self._select_provider(self.provider.provider)
        return True

    def add_output(self, line):
        text = visible(line).strip()
        if text:
            self.output.append(text)
        if self.url is None and (match := search(r"https://[^\s<>]+", text)):
            self.url = match.group()
