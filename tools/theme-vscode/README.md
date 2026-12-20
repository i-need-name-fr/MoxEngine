# Mox Dark

Dark+ of VS Code on black , with the names told apart by what they are :

| What | Colour |
|---|---|
| namespace | red |
| variable , field of a structure | white |
| value of an enum | green |
| macro | orange |
| class , structure | teal , as in Dark+ |
| enum | pale green |
| parameter | white , italic |

C++ is coloured by `clangd` , HLSL by `Mox HLSL` 0.3.0 and newer .

The colours are at the top of `make_theme.py` : change them , run `python make_theme.py` and `python build_vsix.py` , then `code --install-extension mox-dark-0.1.1.vsix` .

Based on Dark+ from microsoft/vscode ( MIT ) .
