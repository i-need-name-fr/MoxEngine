'use strict';

// node test.js [folder with .mox files]
const fs = require('fs');
const path = require('path');
const { validate, DEFAULT_SETS } = require('./validate');

let failed = 0;
const check = (name, ok, extra = '') => { if (!ok) { failed++; console.log('FAIL', name, extra); } };

// 1. every real file has to be clean
const root = process.argv[2] || path.join(__dirname, '..', '..', 'Shaders');
let files = 0;
const walk = (dir) => {
    for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
        const p = path.join(dir, e.name);
        if (e.isDirectory()) walk(p);
        else if (e.name.endsWith('.mox')) {
            files++;
            const d = validate(fs.readFileSync(p, 'utf8'), DEFAULT_SETS);
            check(p, d.length === 0, JSON.stringify(d));
        }
    }
};
walk(root);
console.log(`real files : ${files}`);

// 2. bad inputs : every case has to give exactly the expected message part
const known = DEFAULT_SETS;
// every file needs [stage:...] , so the cases get it in front , except the cases of the stage itself ( badRaw / okRaw )
const S = '[stage:compute]\n';
const badRaw = (name, text, part) => {
    const d = validate(text, known);
    check(name, d.some(x => x.message.includes(part)), JSON.stringify(d));
};
const okRaw = (name, text) => {
    const d = validate(text, known);
    check(name, d.length === 0, JSON.stringify(d));
};
const bad = (name, text, part) => badRaw(name, S + text, part);
const ok = (name, text) => okRaw(name, S + text);

bad('unknown set', '#include Nope<<0>>\n', 'does not exist');
bad('same index', '#include NKPD<<0>>\n#include NRC<<0>>\n', 'already used');
bad('included twice', '#include NKPD<<0>>\n#include NKPD<<1>>\n', 'already included');
bad('general not 0', '#include GENERAL<<1>>\n', 'index 0');
bad('wrong include', '#include NKPD\n', 'wrong #include');
bad('no set for {', '{\n}\n', 'has no set before it');
bad('} alone', '}\n', 'no opened set');
bad('set not included', '[NKPD]\n{\n}\n', 'no set "NKPD"');
bad('not closed', '#include NKPD<<0>>\n[NKPD]\n{\n', 'not closed');
bad('variable outside', '#include NKPD<<0>>\nStorageBuffer a<<ShaderRead>>\n', 'no set');
bad('unknown type', '#include NKPD<<0>>\n[NKPD]\n{\n Buffer a<<ShaderRead>>\n}\n', 'unknown type');
bad('unknown access', '#include NKPD<<0>>\n[NKPD]\n{\n StorageBuffer a<<ShaderReed>>\n}\n', 'unknown access');
bad('pp after access', '#include NKPD<<0>>\n[NKPD]\n{\n StorageBuffer a<<ShaderRead , CURRENT>>\n}\n', 'CURRENT or PREV');
bad('bad pp word', '#include NKPD<<0>>\n[NKPD]\n{\n StorageBuffer a<<CURENT , ShaderRead>>\n}\n', 'CURRENT or PREV');
bad('binding outside general', '#include NKPD<<0>>\n[NKPD]\n{\n StorageBuffer a<<3 , ShaderRead>>\n}\n', 'only in the GENERAL');
bad('general no binding', '#include GENERAL<<0>>\n[GENERAL]\n{\n StorageBuffer a<<ShaderRead>>\n}\n', 'binding first');
bad('duplicate binding', '#include GENERAL<<0>>\n[GENERAL]\n{\n StorageBuffer a<<0 , ShaderRead>>\n StorageBuffer b<<0 , ShaderRead>>\n}\n', 'binding 0 is already used');
bad('duplicate name', '#include NKPD<<0>>\n[NKPD]\n{\n StorageBuffer a<<ShaderRead>>\n StorageBuffer a<<ShaderRead>>\n}\n', 'already declared');
bad('name twice not pp', '#include NKPD<<0>>\n[NKPD]\n{\n StorageBuffer a<<ShaderRead>>\n StorageBuffer a<<CURRENT , ShaderRead>>\n}\n', 'only for a ping pong');
bad('empty declaration', '#include NKPD<<0>>\n[NKPD]\n{\n StorageBuffer a<<>>\n}\n', 'no declaration');
bad('too many tokens', '#include NKPD<<0>>\n[NKPD]\n{\n StorageBuffer a<<CURRENT , ShaderRead , x>>\n}\n', 'unsuitable format');
bad('garbage line', '#include NKPD<<0>>\n[NKPD]\n{\n hello\n}\n', 'undefined format');

ok('ping pong pair', '#include NKPD<<0>>\n[NKPD]\n{\n StorageImage a<<CURRENT , ShaderWrite>>\n StorageImage a<<PREV , ShaderRead>>\n}\n');
ok('RSP : the ping pong reservoirs', '#include RSP<<0>>\n[RSP]\n{\n StorageBuffer reservoirBuffer<<CURRENT , ShaderBoth>>\n StorageBuffer reservoirBuffer<<PREV , ShaderRead>>\n StorageBuffer probeBuffer<<ShaderBoth>>\n UniformBuffer RSPGeneral<<ShaderRead>>\n}\n');
ok('general with binding', '#include GENERAL<<0>>\n[GENERAL]\n{\n StorageBuffer a<<0 , ShaderRead>>\n StorageImage b<<1 , CURRENT , ShaderBoth>>\n}\n');
ok('general without include', '[GENERAL]\n{\n Texture t<<0 , ShaderRead>>\n}\n');
ok('spaces and comments', '// hi\n#include   NKPD <<  0 >>\n\n[NKPD]\n{\n\tStorageBuffer   a  <<  ShaderRead  >>   \n}\r\n');
ok('no spaces around comma', '#include NKPD<<0>>\n[NKPD]\n{\n StorageImage a<<CURRENT,ShaderWrite>>\n}\n');

// [options:...] , the line right after a variable
const V = '#include NKPD<<0>>\n[NKPD]\n{\n StorageBuffer a<<ShaderRead>>\n';
ok('option clean', V + ' [options:clean]\n}\n');
ok('option none indented', V + '\t  [options:none]\n}\n');
ok('option belongs to the last', V + ' StorageBuffer b<<ShaderRead>>\n[options:clean]\n}\n');
bad('unknown option', V + '[options:cleen]\n}\n', 'undefined option');
bad('options not closed', V + '[options:clean\n}\n', 'wrong options line');
bad('options garbage after', V + '[options:clean]x\n}\n', 'wrong options line');
bad('options empty', V + '[options:]\n}\n', 'wrong options line');
bad('option twice', V + '[options:clean]\n[options:clean]\n}\n', 'already set');
ok('several option lines', V + '[options:clean]\n[options:none]\n}\n');
bad('option no variable', '#include NKPD<<0>>\n[NKPD]\n{\n[options:clean]\n}\n', 'no variable before');
bad('option outside brackets', '#include NKPD<<0>>\n[NKPD]\n[options:clean]\n', 'inside of the brackets');
bad('option no set', '[options:clean]\n', 'has no set');
bad('option after }', V + '}\n[options:clean]\n', 'has no set');
bad('option after new set', '#include NKPD<<0>>\n#include NRC<<1>>\n[NKPD]\n{\n StorageBuffer a<<ShaderRead>>\n}\n[NRC]\n{\n[options:clean]\n}\n', 'no variable before');

// options : discard and skip
ok('option discard and skip', V + '[options:discard]\n[options:skip]\n}\n');

// [stage:...] , required , once , outside of the sets , anywhere in the file
const B = '#include NKPD<<0>>\n[NKPD]\n{\n StorageBuffer a<<ShaderRead>>\n}\n';
okRaw('stage compute', '[stage:compute]\n' + B);
okRaw('stage graphics', '[stage:graphics]\n' + B);
okRaw('stage raytracing', '[stage:raytracing]\n' + B);
okRaw('stage transfer', '[stage:transfer]\n' + B);
okRaw('stage at the end', B + '[stage:compute]\n');
okRaw('stage between the sets', '#include NKPD<<0>>\n#include NRC<<1>>\n[NKPD]\n{\n StorageBuffer a<<ShaderRead>>\n}\n  [stage:compute]\n[NRC]\n{\n StorageBuffer b<<ShaderRead>>\n}\n');
badRaw('no stage', B, 'the stage is not defined');
badRaw('unknown stage', '[stage:compte]\n' + B, 'undefined stage');
badRaw('stage not closed', '[stage:compute\n' + B, 'wrong stage line');
badRaw('stage garbage', '[stage:compute]x\n' + B, 'wrong stage line');
badRaw('stage empty', '[stage:]\n' + B, 'wrong stage line');
badRaw('stage twice', '[stage:compute]\n[stage:graphics]\n' + B, 'already declared');
badRaw('stage in the set', '[stage:compute]\n#include NKPD<<0>>\n[NKPD]\n{\n [stage:graphics]\n}\n', 'outside of the sets');

// [dispatch: X , Y , Z] , optional , once , outside of the sets
okRaw('dispatch', '[stage:compute]\n[dispatch: 8 , 8 , 1]\n' + B);
okRaw('dispatch no spaces', '[stage:compute]\n[dispatch:8,8,1]\n' + B);
okRaw('dispatch at the end', '[stage:compute]\n' + B + '[dispatch: 1 , 1 , 1]\n');
badRaw('dispatch 2 numbers', '[stage:compute]\n[dispatch: 8 , 8]\n' + B, 'wrong dispatch line');
badRaw('dispatch not closed', '[stage:compute]\n[dispatch: 8 , 8 , 1\n' + B, 'wrong dispatch line');
badRaw('dispatch garbage', '[stage:compute]\n[dispatch: 8 , 8 , 1]x\n' + B, 'wrong dispatch line');
badRaw('dispatch letters', '[stage:compute]\n[dispatch: a , 8 , 1]\n' + B, 'wrong dispatch line');
badRaw('dispatch zero', '[stage:compute]\n[dispatch: 8 , 0 , 1]\n' + B, 'can not be 0');
badRaw('dispatch twice', '[stage:compute]\n[dispatch: 8 , 8 , 1]\n[dispatch: 8 , 8 , 1]\n' + B, 'already declared');
badRaw('dispatch in the set', '[stage:compute]\n#include NKPD<<0>>\n[NKPD]\n{\n [dispatch: 8 , 8 , 1]\n}\n', 'outside of the sets');

// the position of the error has to point into the line
const d = validate('#include NKPD<<0>>\n[NKPD]\n{\n StorageBuffer a<<ShaderReed>>\n}\n', known)[0];
check('position', d.line === 3 && d.start === 18 && d.end === 28, JSON.stringify(d));

console.log(failed ? `FAILED : ${failed}` : 'all tests passed');
process.exit(failed ? 1 : 0);
