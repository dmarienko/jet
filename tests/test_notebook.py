"""
%jet: the notebook setup puts jet's names in the notebook, over Qubx's of the same name, and shows jet's logo.
"""

from IPython.core.interactiveshell import InteractiveShell

import jet
from jet.notebook import JetMagics


class TestJetMagic:
    def test_jet_puts_every_name_jet_exports_over_others_and_shows_the_logo(self, capsys):
        shell = InteractiveShell.instance()
        shell.register_magics(JetMagics)
        shell.user_ns["simulate"] = "qubx's simulate"
        shell.run_line_magic("jet", "light")
        assert all(shell.user_ns[name] is getattr(jet, name) for name in jet.__all__)
        assert shell.user_ns["simulate"] is jet.simulate
        assert "Just Expression Tester" in capsys.readouterr().out
