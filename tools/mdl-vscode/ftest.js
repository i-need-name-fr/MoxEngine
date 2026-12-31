'use strict';
// node ftest.js
const { validateFmox } = require('./fvalidate');
let failed = 0;
const good = `Family NRC
// comment
Node __compute__ apply
{
    Path = <"NRC/apply">
    PushConstantData = NRC.rate
    IndirectData = MOSS.indirectBuffer
    [Parameter( scale , 0.5f )]
}
Node __multipass__ train
{
    MoxPath = "NRC/train.mox"
    Path = <"NRC/a.hlsl">
    Path = <"NRC/b.hlsl" , "NRC/b.mox">
}
`;
const d = validateFmox(good);
if (d.length) { failed++; console.log('FAIL good', d); }
const node = (body, type = '__compute__') => `Family A\nNode ${type} n\n{\n${body}\n}\n`;
const bad = [
    ['Node __compute__ n\n{\n}\n', 'has no Family'],
    ['Family A\nFamily B\nNode __compute__ n\n{\n}\n', 'already declared'],
    ['Family A b\nNode __compute__ n\n{\n}\n', 'expected : Family Name'],
    [node('Family X'), 'outside of the nodes'],
    [node('', '__wrong__'), 'undefined attribute'],
    ['Family A\n', 'no nodes'],
    ['Family A\nNode __compute__ n\n{\n', 'not finished'],
    [node('PushConstant = abc'), 'PushConstant = value'],
    [node('PushConstant = 1\nPushConstant = 2'), 'already has a push constant'],
    [node('IndirectData = x'), 'IndirectData = Source.name'],
    [node('Path = <"a">\nPath = <"b">'), 'different path'],
    [node('MoxPath = "x"'), 'only a multipass'],
    [node('Path = <"a">\nPath = <"a.hlsl" , "a.mox">'), 'different path'],
    [node('Path = <"a.hlsl">', '__multipass__'), 'has no mox file'],
    [node('[Parameter( a )]'), 'expected : [Parameter'],
    [node('hello'), 'unsupported line'],
];
for (const [text, part] of bad) {
    const r = validateFmox(text);
    if (!r.some((x) => x.message.includes(part))) { failed++; console.log('FAIL', JSON.stringify(text), part, r); }
}
console.log(`cases : ${bad.length + 1} , failed : ${failed}`);
process.exitCode = failed ? 1 : 0;
