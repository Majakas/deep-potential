"""Forwarding for modules that moved into an application subpackage.

A module left at its old name holds one call, ``forward(__name__, "deeppot.milkyway.<module>")``. Imported, the old
name becomes the same module object as the new one, so private names, monkeypatching and ``isinstance`` all behave as
if nothing moved. Run with ``python -m``, it runs the new module as the program.
"""
import importlib
import runpy
import sys


def forward(name, target):
    if name == "__main__":
        runpy.run_module(target, run_name="__main__", alter_sys=True)
    else:
        sys.modules[name] = importlib.import_module(target)
