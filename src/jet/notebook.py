"""
The notebook setup `%jet`, registered when jet is imported in IPython:

    import jet
    %jet           # - Qubx's dark setup, as %qubxd
    %jet light     # - its light one, as %qubxl

Qubx's own setup runs first (its imports, the plots' theme, without its logo), then every name jet exports is put in
the notebook (jet's `simulate` and `ta` over Qubx's), then jet's logo is shown.
"""

from IPython.core.magic import Magics, line_magic, magics_class


@magics_class
class JetMagics(Magics):
    @line_magic
    def jet(self, line: str) -> None:
        """
        %jet [dark | light]: Qubx's notebook setup (dark unless `light`), jet's names, jet's logo.
        """
        import jet

        # - Qubx registers its magics when it is imported in a notebook; a bare IPython shell has none
        if self.shell.find_line_magic("qubx_setup") is not None:
            import qubx

            # - Qubx shows its logo at its setup's first run unless this is set (qubx/_nb_magic.py): jet's alone shows
            setattr(qubx.QubxMagics, "__already_initialized__", True)
            self.shell.run_line_magic("qubx_setup", "light" if "light" in line.split() else "dark")
        self.shell.user_ns.update({name: getattr(jet, name) for name in jet.__all__})
        jet.logo()

    @staticmethod
    def register() -> None:
        """
        Registers %jet in the running IPython shell, if any.
        """
        from IPython import get_ipython

        shell = get_ipython()
        if shell is not None:
            shell.register_magics(JetMagics)
