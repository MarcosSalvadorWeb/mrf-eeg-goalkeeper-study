"""Atalho de compatibilidade; use o módulo snake_case correspondente."""
if __package__:
    from .sufficiency import *  # noqa: F401,F403
else:
    from core.validation.sufficiency import *  # noqa: F401,F403

if __name__ == "__main__":
    executar_experimento_suficiencia()
