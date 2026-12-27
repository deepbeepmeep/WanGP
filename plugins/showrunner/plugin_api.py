# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""What Showrunner offers to other plugins (docs/PLUGINS.md, Working with Showrunner). Its methods, arguments and fields are a contract:
the production document and the page's own web API behind them may change, they may not."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from . import media, production as model

CARDS = ("all", "places", "others")


class ShowrunnerAPI:
    """One plugin's access to Showrunner: self.app_api("showrunner")."""

    def __init__(self, showrunner_plugin, caller):
        self._showrunner_plugin, self._caller = showrunner_plugin, caller

    def _production(self, production: str):
        try:
            return self._showrunner_plugin.showrunner.store.get(production)
        except KeyError as error:
            raise ValueError(error.args[0]) from None

    def add_card_button(self, label: str, url: str, *, cards: str = "all", title: str = "") -> None:
        """A button on the cast cards, opening a page of the plugin's own web app in a new browser tab. {production} and {card} in url become the
        ids of the card it is pressed on. cards: "places" (only the cards of places), "others" (people and things) or "all"."""
        if cards not in CARDS:
            raise ValueError(f"cards is one of {', '.join(CARDS)}, not {cards!r}.")
        page = url.split("?")[0].split("#")[0]
        if not any(page == app.path or page.startswith(f"{app.path}/") for app in self._caller._web_apps):
            raise ValueError(f"A card button opens a page of its plugin: serve {url!r} with register_web_app first.")
        self._showrunner_plugin.card_buttons[self._caller._deepy_plugin_id, label] = {"label": label, "url": url, "cards": cards, "title": title or f"Open in {self._caller.name}"}

    def productions(self) -> list[dict[str, Any]]:
        """The user's productions, archived ones left out: id, title, kind and updated."""
        return [{key: item[key] for key in ("id", "title", "kind", "updated")} for item in self._showrunner_plugin.showrunner.store.catalog() if "error" not in item and not item["archived"]]

    def production(self, production: str) -> dict[str, Any]:
        """A production's cast cards and shots, as they are now. Files are absolute paths, to read only."""
        target = self._production(production)
        doc = target.snapshot()
        file = lambda path: str(target.resolve(path)) if path else None
        settings = lambda shot: shot["generation"]["settings"]
        return {
            "id": doc["id"], "title": doc["title"], "kind": doc["brief"]["kind"], "size": model.resolution(doc["brief"]),
            "cast": [{"id": member["id"], "name": member["name"], "role": member["role"], "place": model.is_place(member), "description": member["description"],
                      "picture": file(member["master"]), "pictures": [file(path) for path in member["images"]], "locked": member["locked"]} for member in doc["cast"]],
            "shots": [{"id": shot["id"], "title": shot["title"], "description": shot["intent"], "cast": list(shot["cast"]), "duration_s": shot["duration_s"],
                       "start_picture": file(settings(shot).get("image_start")), "end_picture": file(settings(shot).get("image_end")),
                       "take": file((model.chosen_take(shot) or {}).get("path")), "locked": shot["locked"]} for shot in doc["shots"]],
        }

    def send_picture(self, production: str, picture: str | Path, *, card: str | None = None, shot: str | None = None, at: str = "start", main: bool = False) -> None:
        """Copy a picture file into a production, for a cast card (added to its pictures; main=True also makes it the one its shots use, as a card's
        first picture always is) or for a shot, as the picture it starts or ends on (at: "start" or "end"). It counts as a change of the user's: call
        it when they ask for it. A card or a shot they locked is refused."""
        if (card is None) == (shot is None):
            raise ValueError("A picture goes to a card or to a shot: give one of the two.")
        if at not in ("start", "end"):
            raise ValueError(f'at is "start" or "end", not {at!r}.')
        if media.kind_of(picture) != "image":
            raise ValueError(f"{Path(picture).name} is not a picture.")
        doc = self._production(production).snapshot()
        item = model.find(doc["cast"], card, "cast member") if card is not None else model.find(doc["shots"], shot, "shot")
        if item["locked"]:
            raise ValueError(f"{item.get('name') or item.get('title') or item['id']} is locked by the user in Showrunner.")
        self._showrunner_plugin.showrunner.upload(production, Path(picture).name, Path(picture), "cast" if card is not None else at, item["id"], move=False, main=main)
