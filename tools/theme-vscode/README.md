# Mox Dark

Dark+ of VS Code on black , with the names told apart by what they are :

| What | Colour |
|---|---|
| namespace | red |
| field of a structure | green |
| macro | orange |
| class , structure | teal , as in Dark+ |
| enum | pale green |
| parameter | light blue , italic |

C++ is coloured by `clangd` , HLSL by `Mox HLSL` 0.3.0 and newer .

The colours are at the top of `make_theme.py` : change them , run `python make_theme.py` and `python build_vsix.py` , then `code --install-extension mox-dark-0.1.0.vsix` .

Based on Dark+ from microsoft/vscode ( MIT ) .
