"""
jet's logo, printed by jet.logo() as Qubx prints its own (qubx.utils.misc.logo).
"""

from importlib.metadata import version

from qubx.utils.misc import cyan, magenta, red, yellow, green


class Banner:
    """
    The braille jet with the package's name, what it stands for (Just Expression Tester) and its version: the body
    in cyan, the engines in yellow.
    """

    BODY = (
        "⠀⠀⠀⠀⠀⣼⣧⠀⠀⠀⠀⠀",
        "⠀⠀⠀⠀⣼⠇⠸⣧⠀⠀⠀⠀",
        "⠀⠀⣠⣾⣿⡄⢠⣿⣷⣄⠀⠀",
        "⡠⠾⠿⣿⣿⣷⣾⣿⣿⠿⠷⢄",
    )
    ENGINES = "⠀⠀⠀⠘⡿⠋⠙⢿⠃⠀⠀⠀"

    @staticmethod
    def show() -> None:
        texts = (
            "",
            red("JET") + f" {red('⎜')}" + cyan(" Just Expression Tester"),
            f"    {red('⎜')}" + green(f" (c) 2026, ver. {magenta(version('jetx'))}"),
            f"    {red('⎜')}",
        )
        rows = [cyan(body) + (f" {text}" if text else "") for body, text in zip(Banner.BODY, texts)]
        print("\n".join([*rows, yellow(Banner.ENGINES)]))
