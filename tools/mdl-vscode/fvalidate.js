'use strict';

// the validator of .fmox files ( a NodeFamily : Family + Node ) . it has NO dependency on vscode .
// the rules have to be the same as in include/MDLCompiler/MDLNodeLib.hpp ( MDLNodeCompiler )

const NODE_TYPES = ['__compute__', '__typical__', '__unique__', '__multipass__'];
const NUMBER = '[+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?';

const FAMILY = /^Family[ \t]*(\S{1,255})$/;
const NODE = /^Node[ \t]*(\S{1,255})[ \t]+(\S{1,255})$/;
const PUSH_DATA = /^PushConstantData[ \t]*=[ \t]*([^. \t]{1,255})\.([^. \t]{1,255})$/;
const PUSH = new RegExp(`^PushConstant[ \\t]*=[ \\t]*${NUMBER}f?$`);
const INDIRECT = /^IndirectData[ \t]*=[ \t]*([^. \t]{1,255})\.([^. \t]{1,255})$/;
const PATH_ONE = /^Path[ \t]*=[ \t]*<[ \t]*"([^"]{1,255})"[ \t]*>$/;
const PATH_TWO = /^Path[ \t]*=[ \t]*<[ \t]*"([^"]{1,255})"[ \t]*,[ \t]*"([^"]{1,255})"[ \t]*>$/;
const MOX_PATH = /^MoxPath[ \t]*=[ \t]*"([^"]{1,255})"$/;
const PARAMETER = new RegExp(`^\\[Parameter\\([ \\t]*([^" \\t,()]{1,255})[ \\t]*,[ \\t]*(?:"[^"]{0,255}"|${NUMBER}f?)[ \\t]*\\)\\]$`);

const DEFAULT_SHADER = '__default__';
const stem = (p) => p.split(/[\\/]/).pop().replace(/\.[^.]*$/, '');

/**
 * @param {string} text the content of the file
 * @returns {{line:number,start:number,end:number,message:string,severity:string}[]}
 */
function validateFmox(text) {
    const diags = [];
    const lines = text.split(/\r?\n/);
    const add = (line, message) => {
        const raw = lines[line] || '';
        diags.push({ line, start: raw.length - raw.trimStart().length, end: raw.trimEnd().length || 1, message, severity: 'error' });
    };

    let family = null;
    let current = null;
    let opened = false;
    const nodes = new Set();

    const binding = (node, line, i) => {
        if (line.startsWith('Push')) {
            if (node.type === '__multipass__') return add(i, `push constants are not supported for a multipass node -> ${node.name}`);
            if (node.push) return add(i, `the node ${node.name} already has a push constant`);
            node.push = true;
            if (line.startsWith('PushConstantData')) {
                if (!PUSH_DATA.test(line)) add(i, 'expected : PushConstantData = Source.name');
            } else if (!PUSH.test(line)) add(i, 'expected : PushConstant = value');
            return;
        }
        if (line.startsWith('Indirect')) {
            if (node.indirect) return add(i, `the node ${node.name} already has an IndirectData`);
            node.indirect = true;
            if (!INDIRECT.test(line)) add(i, 'expected : IndirectData = Source.name');
            return;
        }
        if (line.startsWith('Path')) {
            const one = PATH_ONE.exec(line);
            const two = one ? null : PATH_TWO.exec(line);
            const multi = node.type === '__multipass__';
            if (multi && !two && !(one && one[1].endsWith('.hlsl'))) return add(i, 'a multipass node expects : Path = <"shader.hlsl"> or Path = <"shader.hlsl" , "mox">');
            if (!one && !two) return add(i, 'expected : Path = <"shader"> or Path = <"shader" , "mox">');

            const key = multi ? stem((one || two)[1]) : DEFAULT_SHADER;
            const value = JSON.stringify((one || two).slice(1));
            if (node.paths.has(key)) {
                if (node.paths.get(key).value !== value) add(i, `the node ${node.name} already has a different path for this shader`);
                return;
            }
            if (!multi && node.paths.size) return add(i, `only a multipass node can have several shaders -> ${node.name}`);
            node.paths.set(key, { value, hasMox: !!two, line: i });
            return;
        }
        if (line.startsWith('MoxPath')) {
            if (node.type !== '__multipass__') return add(i, `only a multipass node can declare a MoxPath -> ${node.name}`);
            if (!MOX_PATH.test(line)) return add(i, 'expected : MoxPath = "path"');
            node.sharedMox = true;
            return;
        }
        if (line.startsWith('[Parameter')) {
            const m = PARAMETER.exec(line);
            if (!m) return add(i, 'expected : [Parameter( name , value )]');
            if (node.parameters.has(m[1])) return add(i, `the parameter ${m[1]} is already declared in the node ${node.name}`);
            node.parameters.add(m[1]);
            return;
        }
        add(i, `unsupported line in the node ${node.name}`);
    };

    lines.forEach((raw, i) => {
        const line = raw.replace(/[\r \t]+$/, '').replace(/^[ \t]+/, '');
        if (!line || line.startsWith('//')) return;

        if (line.startsWith('Family')) {
            if (current) return add(i, `Family has to be outside of the nodes , node -> ${current.name}`);
            if (family !== null) return add(i, `the family is already declared -> ${family}`);
            const m = FAMILY.exec(line);
            if (!m) return add(i, 'expected : Family Name');
            family = m[1];
            return;
        }

        if (line.startsWith('Node')) {
            if (current) add(i, `the node ${current.name} is not finished , it needs { ... } before the next node`);
            const m = NODE.exec(line);
            const type = m ? m[1] : '';
            const name = m ? m[2] : '?';
            if (!m) add(i, 'expected : Node __attribute__ Name');
            else if (!NODE_TYPES.includes(type)) add(i, `undefined attribute -> ${type} , expected : ${NODE_TYPES.join(' , ')}`);
            else if (nodes.has(name)) add(i, `the node ${name} is already declared`);
            nodes.add(name);
            // a broken node is still opened , so its lines do not give a row of errors
            current = { name, type, line: i, paths: new Map(), parameters: new Set() };
            opened = false;
            return;
        }

        if (line === '{') {
            if (!current) return add(i, 'the bracket { has no node before it');
            if (opened) return add(i, `the bracket { is opened twice , the node ${current.name} is not closed`);
            opened = true;
            return;
        }

        if (line === '}') {
            if (!opened || !current) return add(i, 'the bracket } has no opened node');
            if (current.type === '__multipass__' && !current.sharedMox) {
                for (const [shader, p] of current.paths) {
                    if (!p.hasMox) add(p.line, `the shader ${shader} has no mox file , give it in Path or declare a MoxPath`);
                }
            }
            current = null;
            opened = false;
            return;
        }

        if (!opened || !current) return add(i, 'the line has to be inside of the brackets of a node');
        binding(current, line, i);
    });

    if (current) add(current.line, `the node ${current.name} is not finished , the file ended without ${opened ? '}' : '{ ... }'}`);
    if (family === null) add(0, 'the file has no Family , expected : Family Name');
    if (!nodes.size) add(0, 'the file has no nodes');
    return diags;
}

module.exports = { validateFmox, NODE_TYPES };
