'use strict';

// the validator of MDL ( Mox Descriptor Language ) . it has NO dependency on vscode , so it can be tested alone ( node test.js ) .
// the rules have to be the same as in include/MDLCompiler/MDLCompiler.hpp ( _implCompileFile and _implProcessAttachmentDeclaration )
// and for the .smox files as in include/MDLCompiler/MDLLib.hpp ( _implAnalyzeFile )

const TYPES = ['StorageBuffer', 'UniformBuffer', 'StorageImage', 'Texture', 'ConstantBuffer', 'SampledImage'];

const ACCESS = [
    'ShaderRead', 'ShaderWrite', 'ShaderBoth',
    'MemoryRead', 'MemoryWrite', 'MemoryBoth',
    'ColorRead', 'ColorWrite', 'ColorBoth',
    'DepthRead', 'DepthWrite', 'DepthBoth',
];

// these two exist only in .smox : they are only read , so a .mox does not declare them
const SMOX_ONLY_TYPES = ['Sampler', 'AccelerationStructure'];
const SMOX_TYPES = [...TYPES, ...SMOX_ONLY_TYPES];

// different words of the same descriptor type
const KIND = {
    StorageBuffer: 'StorageBuffer', UniformBuffer: 'UniformBuffer', ConstantBuffer: 'UniformBuffer', StorageImage: 'StorageImage',
    Texture: 'SampledImage', SampledImage: 'SampledImage', Sampler: 'Sampler', AccelerationStructure: 'AccelerationStructure',
};

const PING_PONG = ['CURRENT', 'PREV'];
const OPTIONS = ['clean', 'none', 'discard', 'skip'];   // [options:clean] ... , one line for each option , right after a variable
const STAGES = ['compute', 'graphics', 'raytracing', 'transfer'];   // [stage:compute] ... , once per file , required
const GENERAL = 'GENERAL';
const GENERAL_INDEX = 0;

// the sets which exist in the engine even if the scan of the sources finds nothing
const DEFAULT_SETS = [
    GENERAL, 'AtmoScat', 'BloomSource', 'LightHub', 'SceneBuffers', 'SceneImages', 'SceneReSTIR',
    'HRC', 'TextureHub', 'VolSource', 'VertexHeap', 'NKPD', 'NRC', 'JDU', 'RSP', 'CascadeShadow',
];

const IDENT = /^[A-Za-z_]\w*$/;

// the same key as AttachmentKey of the compiler
const attachmentKey = (name, pingPong) => (pingPong ? `${name}_${pingPong === 'CURRENT' ? 1 : 0}` : name);

const PARAMETER = /^\[Parameter\(\s*([^"\s,()]{1,255})\s*,\s*(?:"[^"]{1,255}"|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*\)\]$/;

/**
 * a .smox file :  export <name>  {  <Type> <name>  /  <Type> <name><<PREV or CURRENT>>  }
 * @param {string} text the content of the file
 * @returns {{diags:object[], name:?string, entries:Map<string,{kind:string,pingPong:?string,line:number}>}}
 */
function validateSmox(text) {
    const diags = [];
    const add = (line, start, end, message, severity = 'error') => diags.push({ line, start, end, message, severity });
    const entries = new Map();
    const parameters = new Map();     // name -> line
    let name = null;
    let exportLine = null;
    let opened = false;
    let finished = false;

    const lines = text.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
        const raw = lines[i].replace(/\s+$/, '');
        const lead = raw.length - raw.trimStart().length;
        const line = raw.trim();
        const whole = (message, severity) => add(i, lead, raw.length, message, severity);

        if (!line || line.startsWith('//')) continue;

        // [Parameter( name , value )] : any line of the file , takes no binding
        if (line.startsWith('[Parameter')) {
            const m = PARAMETER.exec(line);
            if (!m) { whole('wrong parameter line , expected : [Parameter( name , value )] , where value is int , float or "string"'); continue; }
            if (parameters.has(m[1])) whole(`the parameter "${m[1]}" is declared twice ( line ${parameters.get(m[1]) + 1} )`);
            else parameters.set(m[1], i);
            continue;
        }

        if (line.startsWith('export')) {
            const m = /^export\s+(\S+)$/.exec(line);
            if (!m) { whole('wrong export line , expected : export <name>'); continue; }
            if (name !== null) { whole(`the export is already declared as "${name}" , it can be only one per file`); continue; }
            name = m[1];
            exportLine = i;
            if (!IDENT.test(name)) whole(`the name "${name}" is not an identifier`);
            if (name === GENERAL) whole('the general set can not be exported');
            continue;
        }

        if (line === '{') {
            if (name === null) whole('the bracket { has no export before it , expected : export <name> and then {');
            else if (opened || finished) whole(`the bracket { is opened twice , the export "${name}" can have only one block`);
            opened = true;
            continue;
        }

        if (line === '}') {
            if (!opened) whole('the bracket } has no opened { before it');
            else finished = true;
            opened = false;
            continue;
        }

        if (!opened) { whole('the variable has to be inside export <name> { ... }'); continue; }

        const pp = /^(\S+)\s+([^\s<>]+)\s*<<\s*([^\s<>]+)\s*>>$/.exec(line);
        const m = pp || /^(\S+)\s+([^\s<>]+)$/.exec(line);
        if (!m) { whole('unsupported format , expected : <Type> <name> , <Type> <name><<PREV>> or <Type> <name><<CURRENT>>'); continue; }

        const [, type, variable, side] = m;
        const nameStart = lead + line.indexOf(variable, type.length);
        const onName = (message, severity) => add(i, nameStart, nameStart + variable.length, message, severity);
        const pingPong = pp ? side : null;

        if (pingPong && !PING_PONG.includes(pingPong)) {
            const sideStart = lead + line.indexOf(pingPong, line.indexOf('<<'));
            add(i, sideStart, sideStart + pingPong.length, `unknown ping pong side "${pingPong}" , expected : PREV or CURRENT`);
            continue;
        }
        if (!SMOX_TYPES.includes(type)) {
            add(i, lead, lead + type.length, `unknown type "${type}" , expected : ${SMOX_TYPES.join(' , ')}`);
            continue;
        }
        if (!IDENT.test(variable)) onName(`the name "${variable}" is not an identifier`);

        const kind = KIND[type];
        const sides = [entries.get(`${variable}_0`), entries.get(`${variable}_1`)].filter(e => e && e.pingPong);
        const plain = entries.get(variable);

        if (pingPong ? (plain && !plain.pingPong) : sides.length > 0) {
            onName(`the descriptor "${variable}" is declared both with and without PREV / CURRENT`);
            continue;
        }
        if (pingPong && sides.some(e => e.kind !== kind)) {
            onName(`the ping pong descriptor "${variable}" has a different type on its other side`);
            continue;
        }

        const key = attachmentKey(variable, pingPong);
        const same = entries.get(key);
        if (same) {
            if (same.kind !== kind) onName(`the descriptor "${variable}" is already declared with another type ( line ${same.line + 1} )`);
            else onName(`the descriptor "${variable}" is already declared ( line ${same.line + 1} ) , this line does nothing`, 'warning');
            continue;
        }
        entries.set(key, { kind, pingPong, line: i });
    }

    const last = Math.max(lines.length - 1, 0);
    if (name === null) add(0, 0, lines[0].length, 'no export was found , expected : export <name>');
    else if (opened) add(last, 0, lines[last].length, `the export "${name}" is not closed , the file ended without }`);
    else if (!finished) add(exportLine, 0, lines[exportLine].length, `the export "${name}" has no block { ... }`);
    else if (entries.size === 0) add(exportLine, 0, lines[exportLine].length, `the export "${name}" has no descriptors , MDLAutoCluster can not be made from it`, 'warning');

    return { diags, name, entries };
}

/**
 * @param {string} text the content of the file
 * @param {Iterable<string>} knownSets the names of the sets which exist ( SourceClusters )
 * @param {{readImport?:(path:string)=>{found:boolean,text?:string,fullPath?:string,hint?:string}}} [io] how to read the file of an import , without it only the format of the line is checked
 * @returns {{line:number,start:number,end:number,message:string,severity:'error'|'warning'}[]} line and columns are 0 based
 */
function validate(text, knownSets, io = {}) {
    const diags = [];
    const known = new Set(knownSets);
    const add = (line, start, end, message, severity = 'error') => diags.push({ line, start, end, message, severity });

    const sets = new Map();           // name -> { index , line , imported? : the entries of the .smox }
    const importedPaths = new Set();
    const content = new Map();        // set name -> { keys : Set , names : Map<name , {pingPong}[]> , bindings : Map<binding , name> }
    let open = null;                  // { name , line }
    let braces = false;
    let dispatchLine = null;          // the line of [dispatch: X , Y , Z] , optional , only one
    let stageLine = null;             // the line of [stage:...] , it is required and can be only one
    let last = null;                  // the last variable of the open set : { name , options : string[] } , the [options:...] line belongs to it

    const lines = text.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
        const raw = lines[i].replace(/\s+$/, '');
        const lead = raw.length - raw.trimStart().length;
        const line = raw.trim();
        const whole = (message, severity) => add(i, lead, raw.length, message, severity);

        if (!line || line.startsWith('//')) continue;

        // ---- #include SetName<<index>>
        if (line.startsWith('#include')) {
            const m = /^#include\s+([^\s<]+)\s*<<\s*(\d+)\s*>>$/.exec(line);
            if (!m) {
                whole('wrong #include , expected : #include <SetName><<index>>');
                continue;
            }

            const name = m[1];
            const index = Number(m[2]);
            const nameStart = lead + line.indexOf(name, '#include'.length);
            const nameEnd = nameStart + name.length;

            if (!known.has(name)) {
                add(i, nameStart, nameEnd, `the set "${name}" does not exist , known sets : ${[...known].sort().join(' , ')}`);
            }

            if (name === GENERAL && index !== GENERAL_INDEX) {
                whole(`the general set has to have the index ${GENERAL_INDEX} , but it is ${index}`);
            }

            if (sets.has(name)) {
                add(i, nameStart, nameEnd, `the set "${name}" is already included ( line ${sets.get(name).line + 1} )`);
                continue;
            }

            let clash = null;
            for (const [other, data] of sets) {
                if (data.index === index) { clash = other; break; }
            }
            if (clash !== null) {
                whole(`the index ${index} of the set "${name}" is already used by the set "${clash}"`);
            }

            sets.set(name, { index, line: i });
            continue;
        }

        // ---- import<<index>> "path/to/file.smox"
        if (line.startsWith('import')) {
            const m = /^import\s*<<\s*(\d+)\s*>>\s*"([^"]+)"$/.exec(line);
            if (!m) {
                whole('wrong import , expected : import<<index>> "path"');
                continue;
            }
            if (open) {
                whole(`the import has to be outside of the sets , but the set "${open.name}" is open`);
                continue;
            }

            const index = Number(m[1]);
            const file = m[2];
            const fileStart = lead + line.indexOf('"') + 1;
            const onPath = (message) => add(i, fileStart, fileStart + file.length, message);

            if (importedPaths.has(file) || !io.readImport) continue;   // the same file twice is not a mistake

            const result = io.readImport(file);
            if (!result.found) {
                onPath(`the file "${file}" does not exist${result.fullPath ? ` , looked for ${result.fullPath}` : ''}${result.hint ? ` , write "${result.hint}"` : ''}`);
                continue;
            }

            const smox = validateSmox(result.text);
            const broken = smox.diags.find(d => d.severity === 'error');
            if (broken) {
                onPath(`the file has an error , line ${broken.line + 1} : ${broken.message}`);
                continue;
            }

            if (sets.has(smox.name)) {
                onPath(`the set "${smox.name}" is already included ( line ${sets.get(smox.name).line + 1} )`);
                continue;
            }

            let clash = null;
            for (const [other, data] of sets) {
                if (data.index === index) { clash = other; break; }
            }
            if (clash !== null) {
                whole(`the index ${index} of the set "${smox.name}" is already used by the set "${clash}"`);
            }

            sets.set(smox.name, { index, line: i, imported: smox.entries });
            importedPaths.add(file);
            continue;
        }

        // ---- {
        if (line.startsWith('{')) {
            if (line !== '{') {
                whole('nothing is allowed after { on the same line');
            }
            if (!open) {
                whole('the bracket { has no set before it , expected : [SetName] and then {');
            } else if (braces) {
                whole(`the bracket { is opened twice , the set "${open.name}" is not closed`);
            }
            braces = true;
            continue;
        }

        // ---- }
        if (line.startsWith('}')) {
            if (line !== '}') {
                whole('nothing is allowed after } on the same line');
            }
            if (!open || !braces) {
                whole('the bracket } has no opened set , every } needs [SetName] and { before it');
            }
            braces = false;
            open = null;
            last = null;
            continue;
        }

        // ---- [stage:compute] / graphics / raytracing / transfer , once per file , outside of the sets , can be anywhere
        if (line.startsWith('[stage:')) {
            const m = /^\[stage:([^\]]+)\]$/.exec(line);
            if (!m) {
                whole('wrong stage line , expected : ' + STAGES.map(s => `[stage:${s}]`).join(' , '));
                continue;
            }

            const stage = m[1];
            const stStart = lead + '[stage:'.length;
            const stEnd = stStart + stage.length;

            if (!STAGES.includes(stage)) {
                add(i, stStart, stEnd, `undefined stage "${stage}" , expected : ${STAGES.join(' , ')}`);
                continue;
            }
            if (open) {
                whole(`the stage has to be outside of the sets , but the set "${open.name}" is open`);
                continue;
            }
            if (stageLine !== null) {
                whole(`the stage is already declared ( line ${stageLine + 1} ) , it can be only one per file`);
                continue;
            }
            stageLine = i;
            continue;
        }

        // ---- [dispatch: X , Y , Z] : the size of ONE work group ( like numthreads ) , once per file , outside of the sets , optional
        if (line.startsWith('[dispatch:')) {
            const m = /^\[dispatch:\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]$/.exec(line);
            if (!m) {
                whole('wrong dispatch line , expected : [dispatch: X , Y , Z] , for example [dispatch: 8 , 8 , 1]');
                continue;
            }
            if (Number(m[1]) === 0 || Number(m[2]) === 0 || Number(m[3]) === 0) {
                whole('the size of the work group can not be 0');
                continue;
            }
            if (dispatchLine !== null) {
                whole(`the dispatch is already declared ( line ${dispatchLine + 1} ) , it can be only one per file`);
                continue;
            }
            if (open) {
                whole(`the dispatch has to be outside of the sets , but the set "${open.name}" is open`);
                continue;
            }
            dispatchLine = i;
            continue;
        }

        // ---- [options:clean] or [options:none] , right after a variable
        if (line.startsWith('[options:')) {
            const m = /^\[options:([^\]]+)\]$/.exec(line);
            if (!m) {
                whole('wrong options line , expected : ' + OPTIONS.map(o => `[options:${o}]`).join(' , '));
                continue;
            }

            const option = m[1];
            const optStart = lead + '[options:'.length;
            const optEnd = optStart + option.length;

            if (!OPTIONS.includes(option)) {
                add(i, optStart, optEnd, `undefined option "${option}" , expected : ${OPTIONS.join(' , ')}`);
                continue;
            }

            if (!open) {
                whole('the options line has no set , it has to be inside [SetName] { ... } after a variable');
                continue;
            }
            if (!braces) {
                whole(`the options line has to be inside of the brackets of the set "${open.name}"`);
                continue;
            }
            if (!last) {
                whole(`the options line has no variable before it in the set "${open.name}" , it has to go right after the variable`);
                continue;
            }

            // a variable can have several options , one [options:...] line for each ( the same as in the compiler )
            // "none" is not stored , it means no option , so only the stored ones can be repeated
            if (last.options.includes(option)) {
                add(i, optStart, optEnd, `the option "${option}" is already set for the variable "${last.name}"`);
            } else if (option !== 'none') {
                last.options.push(option);
            }
            continue;
        }

        // ---- [SetName]
        if (line.startsWith('[')) {
            const m = /^\[([^\]]+)\]$/.exec(line);
            if (!m) {
                whole('wrong set line , expected : [SetName]');
                continue;
            }

            const name = m[1];
            if (open) {
                whole(`the set "${open.name}" is not closed with } , but the set [${name}] starts`);
            }

            if (!sets.has(name)) {
                if (name !== GENERAL) {
                    whole(`no set "${name}" was found , it has to be included above : #include ${name}<<index>>`);
                } else {
                    // GENERAL can be used without #include , it is always the index 0
                    let clash = null;
                    for (const [other, data] of sets) {
                        if (data.index === GENERAL_INDEX) { clash = other; break; }
                    }
                    if (clash !== null) {
                        whole(`the index ${GENERAL_INDEX} of the general set is already used by the set "${clash}"`);
                    }
                    sets.set(GENERAL, { index: GENERAL_INDEX, line: i });
                }
            }

            open = { name, line: i };
            braces = false;
            last = null;
            continue;
        }

        // ---- Type name<<declaration>>
        const m = /^(\S+)\s+([^\s<]+)\s*<<([^>]*)>>$/.exec(line);
        if (!m) {
            whole('undefined format , expected : Type name<<ACCESS>> , for example : StorageBuffer generalBuffer<<ShaderRead>>');
            continue;
        }

        const [, type, name, decl] = m;
        const typeStart = lead;
        const nameStart = lead + line.indexOf(name, type.length);
        const declStart = lead + line.indexOf('<<', type.length) + 2;

        if (!open || !braces) {
            whole('the variable has no set , it has to be inside [SetName] { ... }');
            continue;
        }

        if (SMOX_ONLY_TYPES.includes(type)) {
            add(i, typeStart, typeStart + type.length, `"${type}" is written only in a .smox , a .mox does not declare it ( it is only read )`);
            continue;
        }

        if (!TYPES.includes(type)) {
            add(i, typeStart, typeStart + type.length, `unknown type "${type}" , expected : ${TYPES.join(' , ')}`);
        }

        if (!IDENT.test(name)) {
            add(i, nameStart, nameStart + name.length, `the name "${name}" is not an identifier`);
        }

        // the tokens of the declaration , with the columns
        const tokens = [];
        let offset = 0;
        for (const part of decl.split(',')) {
            const t = part.trim();
            const col = declStart + offset + (part.length - part.trimStart().length);
            tokens.push({ t, start: col, end: col + t.length });
            offset += part.length + 1;
        }

        if (decl.trim() === '') {
            add(i, declStart - 2, declStart + decl.length + 2, 'the variable has no declaration <<>> , expected : <<ACCESS>>');
            continue;
        }

        const isGeneral = open.name === GENERAL;
        let binding = null;
        let k = 0;

        if (isGeneral) {
            if (!/^\d+$/.test(tokens[0].t)) {
                add(i, tokens[0].start, tokens[0].end, 'the GENERAL set needs the binding first : <<binding , ACCESS>> or <<binding , CURRENT or PREV , ACCESS>>');
                continue;
            }
            binding = Number(tokens[0].t);
            k = 1;
        } else if (/^\d+$/.test(tokens[0].t)) {
            add(i, tokens[0].start, tokens[0].end, 'the binding is written only in the GENERAL set , the sets of SourceClusters have no binding');
            continue;
        }

        const rest = tokens.slice(k);
        let pingPong = null;
        let access = null;

        if (rest.length === 2) {
            if (!PING_PONG.includes(rest[0].t)) {
                add(i, rest[0].start, rest[0].end, `expected CURRENT or PREV , got "${rest[0].t}"`);
                continue;
            }
            pingPong = rest[0].t;
            access = rest[1];
        } else if (rest.length === 1) {
            access = rest[0];
        } else {
            const extra = rest[Math.min(rest.length - 1, 2)];
            add(i, extra.start, extra.end, 'unsuitable format of the declaration , expected : <<ACCESS>> or <<CURRENT or PREV , ACCESS>>' + (isGeneral ? ' with the binding first' : ''));
            continue;
        }

        if (!ACCESS.includes(access.t)) {
            const hint = PING_PONG.includes(access.t) ? ' ( CURRENT and PREV go BEFORE the access )' : '';
            add(i, access.start, access.end, `unknown access "${access.t}"${hint} , expected : ${ACCESS.join(' , ')}`);
            continue;
        }

        // ---- duplicates inside of the set
        if (!content.has(open.name)) content.set(open.name, { keys: new Set(), names: new Map(), bindings: new Map() });
        const c = content.get(open.name);

        const key = attachmentKey(name, pingPong);

        // ---- the variable of an imported set has to be in its .smox with the same type and ping pong
        const imported = sets.get(open.name)?.imported;
        if (imported) {
            const onName = (message) => add(i, nameStart, nameStart + name.length, message);
            const entry = imported.get(key);
            if (!entry || Boolean(entry.pingPong) !== Boolean(pingPong)) {
                const plain = imported.get(name);
                const hasPlain = plain && !plain.pingPong;
                const hasSide = ['_0', '_1'].some(s => imported.get(name + s)?.pingPong);
                if (!hasPlain && !hasSide) onName(`the set "${open.name}" has no descriptor "${name}"`);
                else if (!pingPong) onName(`the descriptor "${name}" of the set "${open.name}" is a ping pong one , it needs CURRENT or PREV`);
                else if (hasPlain) onName(`the descriptor "${name}" of the set "${open.name}" is not a ping pong one , remove CURRENT / PREV`);
                else onName(`the descriptor "${name}" of the set "${open.name}" has no ${pingPong} side in the .smox`);
            } else if (TYPES.includes(type) && KIND[type] !== entry.kind) {
                add(i, typeStart, typeStart + type.length, `wrong type of "${name}" , it is ${type} here , but ${entry.kind} in the .smox of the set "${open.name}"`);
            }
        }

        if (c.keys.has(key)) {
            add(i, nameStart, nameStart + name.length, `the descriptor "${name}" is already declared in the set "${open.name}"`);
            continue;
        }

        const same = c.names.get(name) || [];
        if (same.length > 0 && !(pingPong && same.every(p => p))) {
            add(i, nameStart, nameStart + name.length, `the descriptor "${name}" is already declared in the set "${open.name}" , the same name twice is allowed only for a ping pong resource ( CURRENT and PREV )`);
            continue;
        }
        same.push(pingPong);
        c.names.set(name, same);
        c.keys.add(key);
        last = { name, options: [] };

        // the binding has to be unique only in GENERAL
        if (isGeneral) {
            if (c.bindings.has(binding)) {
                add(i, tokens[0].start, tokens[0].end, `the binding ${binding} is already used in the GENERAL set by "${c.bindings.get(binding)}"`);
            } else {
                c.bindings.set(binding, name);
            }
        }
    }

    if (open) {
        add(open.line, 0, lines[open.line].length, `the set "${open.name}" is not closed , the file ended without }`);
    }

    // the stage is required : the barriers are made for it , there is no default
    if (stageLine === null) {
        add(0, 0, lines[0].length, `the stage is not defined , add one of ${STAGES.map(s => `[stage:${s}]`).join(' , ')} to the file`);
    }

    return diags;
}

module.exports = { validate, validateSmox, SMOX_TYPES, TYPES, ACCESS, PING_PONG, OPTIONS, STAGES, DEFAULT_SETS, GENERAL };
