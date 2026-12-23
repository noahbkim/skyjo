"""A single isolated search process, with places for two waiting players."""

import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from threading import Lock

from .game_service import GameError, Store
from .native_runtime import OPPONENT_ID, load_opponent


def _initialize(path, artifact):
    global _store, _opponent
    # Under contention, serve the board and SSH before background search.
    os.nice(5)
    _store = Store(path, OPPONENT_ID)
    _opponent = load_opponent(artifact)


def _ready():
    return dict(_opponent.match_metadata)


def _calculate(command, player, args):
    try:
        if command == "start":
            view = _store.start(player, _opponent)
        else:
            view = _store.move(player, *args, _opponent)
        return 200, view
    except GameError as exc:
        return exc.status, str(exc)


class Busy(GameError):
    def __init__(self):
        super().__init__(503, "The tables are busy. Try your move again in a moment.")


class TurnQueue:
    def __init__(self, path, artifact):
        self.path = path
        self.artifact = artifact
        self.lock = Lock()
        self.players = set()
        self.pool = self._new_pool()
        self.match_metadata = self.pool.submit(_ready).result(timeout=45)

    def _new_pool(self):
        return ProcessPoolExecutor(
            max_workers=1,
            mp_context=get_context("spawn"),
            initializer=_initialize,
            initargs=(self.path, self.artifact),
        )

    def run(self, command, player, *args):
        with self.lock:
            if player in self.players or len(self.players) >= 3:
                raise Busy()
            self.players.add(player)
            pool = self.pool
        try:
            status, data = pool.submit(_calculate, command, player, args).result()
        except BrokenProcessPool:
            with self.lock:
                if self.pool is pool:
                    pool.shutdown(wait=False, cancel_futures=True)
                    self.pool = self._new_pool()
            raise Busy() from None
        finally:
            with self.lock:
                self.players.discard(player)
        if status != 200:
            raise GameError(status, data)
        return data

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
