# MDL - Mox Descriptor Language

Highlighting and validation of the `.mox` and `.smox` files ( MDL ) in VS Code .

## .smox and import

```
export HRC
{
    StorageBuffer HRCReservoirBuffer
    StorageImage history<<PREV>>
    StorageImage history<<CURRENT>>
    Sampler linearSampler
    AccelerationStructure scene
}
```

In a `.mox` : `import<<9>> "include/moxSourceCluster/HRC.smox"` . The path is counted from the root of the project ( the folder with `CMakeLists.txt` above the `.mox` file ) .

Checked while typing :

- the `.smox` : one `export` , one block , the types ( with `Sampler` and `AccelerationStructure` , which exist only here ) , `PREV` / `CURRENT` , repeated names
- the `.smox` parameters : `[Parameter( name , value )]` , value is int , float or `"string"` , any line of the file , the name is unique
- `import` : the file exists , it has no errors , the name of the set and the index are free
- the variables of an imported set : the name , the type and the ping pong are the same as in the `.smox`

## .fmox ( NodeFamily )

```
Family NRC

Node __compute__ apply
{
    Path = <"NRC/apply">
    PushConstantData = NRC.rate
    IndirectData = MOSS.indirectBuffer
    [Parameter( scale , 0.5f )]
}
```

The rules are the same as in `include/MDLCompiler/MDLNodeLib.hpp` : `Family` is required and only one , the node types , the brackets , the lines of a node . Test : `node ftest.js` .

## What is checked

- `#include Set<<index>>` : the set exists ( SourceCluster ) , the index is unique , GENERAL is the index 0 , no double include
- `[Set]` + `{ ... }` : the set is included above , the brackets are balanced , no set is left open
- `Type name<<...>>` : the type , the access , `CURRENT` / `PREV` before the access , no extra tokens
- the binding only in GENERAL and unique there , the same name twice only for a ping pong pair
- `[stage:compute]` / `graphics` / `raytracing` / `transfer` : **required** , the pipeline stage of the pass ( the barriers are made for it ) ; once per file , outside of the sets , can be anywhere in the file ; no stage = an error on the first line
- `[dispatch: X , Y , Z]` : the size of ONE work group ( the same as `[numthreads(X , Y , Z)]` of the shader ) ; **optional** for the file , but a `ComputeNode` needs it ( it divides the amount of threads by this size ) ; once per file , outside of the sets , the numbers are not 0
- `[options:clean]` / `none` / `discard` / `skip` : the line goes right after the variable it belongs to , inside of the brackets of the set ; the option exists , no set or no variable before it , a variable can have several option lines , the same option twice is an error ( `none` means no option and is not stored ) ; `skip` = no barrier for the attachment

The names of the sets are taken from the C++ sources of the open folder ( `static const std::string Name = "..."` in `**/include/**/*.hpp` ) , the scan is async .
The settings : `mdl.extraSets` , `mdl.sourceGlobs` . The command : `MDL : Rescan the sets of SourceClusters` .

## Install ( any machine )

```
code --install-extension mdl-validator-0.4.0.vsix
```

Rebuild after a change : `python build_vsix.py` . Test of the rules : `node test.js` .
The rules have to be the same as in `include/MDLCompiler/MDLCompiler.hpp` and `include/MDLCompiler/MDLLib.hpp` .
