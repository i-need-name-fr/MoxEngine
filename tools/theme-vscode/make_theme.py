"""Makes themes/mox-dark.json : Dark+ of the installed VS Code + the colours below .
python make_theme.py
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- the colours to play with
RED = "#F26D78"         # namespaces
WHITE = "#EDEDED"       # variables , parameters and the fields of the structures : a function next to them is yellow
GREEN = "#8FD694"       # the values of enums
ORANGE = "#FF9E64"      # macros
TEAL = "#4EC9B0"        # classes , the same as Dark+
ENUM = "#B8D7A3"        # enums
COMMENT = "#5C7F4C"     # a little darker than Dark+ , the green of the enums is not lost among the comments

EDITOR = "#0A0A0A"
SIDE = "#0E0E0E"        # the side bar , the tabs , the panel
RAISED = "#161616"      # menus , suggestions , inputs
LINE = "#222222"        # borders

base = sorted(glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\Programs\Microsoft VS Code\*\resources\app\extensions\theme-defaults\themes")), key=os.path.getmtime)[-1]
load = lambda n: json.load(open(os.path.join(base, n), encoding="utf-8"))
vs, plus = load("dark_vs.json"), load("dark_plus.json")

colors = dict(vs["colors"])
colors.update({
    "editor.background": EDITOR, "editorGutter.background": EDITOR, "editorPane.background": EDITOR, "breadcrumb.background": EDITOR, "minimap.background": EDITOR,
    "terminal.background": EDITOR, "tab.activeBackground": EDITOR, "tab.selectedBackground": EDITOR, "tab.activeBorderTop": RED,
    "sideBar.background": SIDE, "activityBar.background": SIDE, "panel.background": SIDE, "titleBar.activeBackground": SIDE, "titleBar.inactiveBackground": SIDE,
    "statusBar.background": SIDE, "statusBar.foreground": "#BBBBBB", "statusBar.noFolderBackground": SIDE, "statusBar.inactiveBackground": SIDE, "statusBar.debuggingBackground": "#7A2E35", "statusBar.border": LINE,
    "editorGroupHeader.tabsBackground": SIDE, "tab.inactiveBackground": SIDE, "tab.border": SIDE, "editorGroupHeader.tabsBorder": LINE, "editorGroupHeader.connectedTabsBackground": SIDE,
    "sideBar.border": LINE, "activityBar.border": LINE, "panel.border": LINE, "editorGroup.border": LINE, "titleBar.border": LINE, "widget.border": LINE,
    "editorWidget.background": RAISED, "editorSuggestWidget.background": RAISED, "editorHoverWidget.background": RAISED, "editorSuggestWidget.border": "#2E2E2E", "editorHoverWidget.border": "#2E2E2E", "editorSuggestWidget.selectedBackground": "#2B2226",
    "quickInput.background": RAISED, "menu.background": RAISED, "dropdown.background": RAISED, "input.background": RAISED, "notifications.background": RAISED, "peekViewEditor.background": SIDE, "peekViewResult.background": RAISED,
    "editor.lineHighlightBackground": "#FFFFFF08", "editor.lineHighlightBorder": "#00000000", "editorLineNumber.foreground": "#4A4A4A", "editorLineNumber.activeForeground": RED,
    "editorIndentGuide.background1": "#1E1E1E", "editorIndentGuide.activeBackground1": "#4A4A4A", "editor.inactiveSelectionBackground": "#2A2D31", "editorStickyScroll.background": SIDE, "editorInlayHint.background": "#FFFFFF0A", "editorInlayHint.foreground": "#7A7A7A",
    "list.hoverBackground": "#1A1A1A", "list.activeSelectionBackground": "#2B2226", "list.inactiveSelectionBackground": "#1E1E1E", "activityBarBadge.background": RED, "activityBarBadge.foreground": "#101010", "badge.background": RED, "badge.foreground": "#101010",
    "modernActivityBarItem.activeBackground": RAISED, "modernActivityBar.border": LINE, "surface.border": LINE,
})

rule = lambda name, scope, fg, **k: {"name": name, "scope": scope, "settings": {"foreground": fg, **k}}
tokens = vs["tokenColors"] + plus["tokenColors"] + [
    rule("comments", ["comment", "punctuation.definition.comment"], COMMENT),
    rule("namespaces", ["entity.name.namespace", "entity.name.scope-resolution", "entity.name.type.namespace", "entity.name.type.module"], RED),
    rule("variables and fields", ["variable", "variable.other.property", "variable.other.member", "variable.other.object", "variable.other.object.property", "variable.other.constant", "variable.parameter", "meta.definition.variable.name", "entity.name.variable"], WHITE),
    rule("this", ["variable.language"], "#569CD6"),
    rule("the values of enums", ["variable.other.enummember"], GREEN),
    rule("macros", ["entity.name.function.preprocessor", "entity.name.function.macro"], ORANGE),
    rule("HLSL : the semantics", ["support.constant.semantic.hlsl"], "#D7BA7D"),
    rule("MDL : the sets", ["entity.name.type.set.mdl"], RED),
    rule("MDL : the access", ["support.constant.access.mdl"], GREEN),
]

# clangd ( C++ ) and Mox HLSL say what every name is : these win over the rules above
semantic = {**vs["semanticTokenColors"], **plus["semanticTokenColors"],
    "namespace": RED,
    "property": WHITE,
    "macro": ORANGE,
    "class": TEAL, "struct": TEAL, "type": TEAL, "interface": TEAL,
    "enum": ENUM,
    "enumMember": GREEN,
    "typeParameter": {"foreground": TEAL, "italic": True}, "concept": {"foreground": TEAL, "italic": True},
    "function": "#DCDCAA", "method": "#DCDCAA",
    "variable": WHITE, "parameter": {"foreground": WHITE, "italic": True},
    "comment": "#6B6B6B",       # clangd : the code that #if has cut out
}

out = os.path.join(HERE, "themes", "mox-dark.json")
json.dump({"$schema": "vscode://schemas/color-theme", "name": "Mox Dark", "type": "dark", "semanticHighlighting": True, "colors": colors, "tokenColors": tokens, "semanticTokenColors": semantic}, open(out, "w", encoding="utf-8"), indent=2)
print("made", out, "from", base)
