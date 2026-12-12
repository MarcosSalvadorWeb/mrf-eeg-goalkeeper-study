"""Atalho de compatibilidade; use o módulo snake_case correspondente."""
if __package__:
    from .analyze_complexity import *  # noqa: F401,F403
else:
    from core.structure_selection.analyze_complexity import *  # noqa: F401,F403

if __name__ == "__main__":
    main()
