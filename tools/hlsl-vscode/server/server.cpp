// mox-hlsl server : HLSL for the editor on top of dxcompiler.dll ( the IntelliSense API of DXC + the real compiler )
//
// request  ( stdin )  : "<id> <command> <count of the fields>\n" , then every field as "<size>\n<bytes>"
// response ( stdout ) : one line of JSON , {"id":..,"result":..}
//
// every request works on the FLAT text of a shader : all its #include are expanded here , from the disk or from the unsaved text of the editor .
// so a changed header is seen at once , and a completion inside of a header works ( DXC does not complete inside of an included file ) .
// the line map of the flat text brings every position back to its file

#include <windows.h>
#include <unknwn.h>
#include <fcntl.h>
#include <io.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <dxc/dxcapi.h>
#include "dxcisense.h"

namespace fs = std::filesystem;

static const IID IID_Sense     = {0xb1f99513 , 0x46d6 , 0x4112 , {0x81 , 0x69 , 0xdd , 0x0d , 0x60 , 0x53 , 0xf1 , 0x7d}};
static const IID IID_Compiler3 = {0x228B4687 , 0x5A6A , 0x4730 , {0x90 , 0x0C , 0x97 , 0x02 , 0xB2 , 0x20 , 0x3F , 0x54}};
static const IID IID_Result    = {0x58346CDA , 0xDDE7 , 0x4497 , {0x94 , 0x61 , 0x6F , 0x87 , 0xAF , 0x5E , 0x06 , 0x59}};
static const IID IID_BlobUtf8  = {0x3DA636C9 , 0xBA71 , 0x4024 , {0xA3 , 0x01 , 0x30 , 0xCB , 0xF1 , 0x25 , 0x30 , 0x5B}};

static const char* FLAT = "flat.hlsl";

// the IntelliSense API has no SPIR-V mode , so it does not know the namespace vk : one unknown type there broke the rest of the file
static const char* PRELUDE =
    "namespace vk{ "
    "template<typename T , T v> struct integral_constant{ static const T value = v; }; "
    "template<typename T> struct Literal{}; "
    "template<uint Opcode , uint Size , uint Alignment , typename A = int , typename B = int , typename C = int , typename D = int , typename E = int> struct SpirvType{ int opaque; }; "
    "template<uint Opcode , typename A = int , typename B = int , typename C = int , typename D = int , typename E = int> struct SpirvOpaqueType{ int opaque; }; "
    "template<typename T , uint Alignment = 4> struct BufferPointer{ T value; T Get(){ return value; } }; "
    "static const uint CrossDeviceScope = 0; static const uint DeviceScope = 1; static const uint WorkgroupScope = 2; static const uint SubgroupScope = 3; static const uint InvocationScope = 4; static const uint QueueFamilyScope = 5; "
    "uint64_t ReadClock(uint scope); "
    "} template<typename T> T mox_flat_make();\n";

// ---------------------------------------------------------------------------------------------------------------- helpers

template<class T> struct Com
{
    T* p{};
    Com() = default;
    Com(const Com&) = delete;
    Com& operator=(const Com&) = delete;
    Com(Com&& o) noexcept : p(o.p){ o.p = nullptr; }
    Com& operator=(Com&& o) noexcept { if(this != &o){ reset(); p = o.p; o.p = nullptr; } return *this; }
    ~Com(){ reset(); }
    void reset(){ if(p) p->Release(); p = nullptr; }
    T** out(){ reset(); return &p; }
    T* operator->() const { return p; }
    explicit operator bool() const { return p != nullptr; }
};

static std::string take(LPSTR s)
{
    if(!s) return {};
    std::string r(s);
    CoTaskMemFree(s);
    return r;
}

static std::string take(BSTR s)
{
    if(!s) return {};
    const int n = WideCharToMultiByte(CP_UTF8 , 0 , s , -1 , nullptr , 0 , nullptr , nullptr);
    std::string r(n > 0 ? n - 1 : 0 , '\0');
    if(n > 1) WideCharToMultiByte(CP_UTF8 , 0 , s , -1 , r.data() , n , nullptr , nullptr);
    SysFreeString(s);
    return r;
}

static std::wstring wide(const std::string& s)
{
    const int n = MultiByteToWideChar(CP_UTF8 , 0 , s.data() , (int)s.size() , nullptr , 0);
    std::wstring r(n , L'\0');
    MultiByteToWideChar(CP_UTF8 , 0 , s.data() , (int)s.size() , r.data() , n);
    return r;
}

static std::string narrow(const std::wstring& s)
{
    const int n = WideCharToMultiByte(CP_UTF8 , 0 , s.data() , (int)s.size() , nullptr , 0 , nullptr , nullptr);
    std::string r(n , '\0');
    WideCharToMultiByte(CP_UTF8 , 0 , s.data() , (int)s.size() , r.data() , n , nullptr , nullptr);
    return r;
}

static std::string json(const std::string& s)
{
    std::string r = "\"";
    for(const unsigned char c : s)
    {
        if(c == '"') r += "\\\"";
        else if(c == '\\') r += "\\\\";
        else if(c == '\n') r += "\\n";
        else if(c == '\t') r += "\\t";
        else if(c < 0x20){ char b[8]; snprintf(b , sizeof b , "\\u%04x" , c); r += b; }
        else r += (char)c;
    }
    return r + "\"";
}

static std::vector<std::string> splitLines(const std::string& s)
{
    std::vector<std::string> r;
    std::stringstream in(s);
    for(std::string l; std::getline(in , l);)
    {
        if(!l.empty() && l.back() == '\r') l.pop_back();
        if(!l.empty()) r.push_back(l);
    }
    return r;
}

static bool isId(const char c){ return isalnum((unsigned char)c) || c == '_'; }

static std::string trim(const std::string& s)
{
    const size_t a = s.find_first_not_of(" \t\r\n") , b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string{} : s.substr(a , b - a + 1);
}

// ---------------------------------------------------------------------------------------------------------------- files

static std::string slashes(std::string s){ std::replace(s.begin() , s.end() , '\\' , '/'); return s; }

static std::string keyOf(const std::string& path)
{
    std::string s = slashes(narrow(fs::path(wide(path)).lexically_normal().wstring()));
    for(char& c : s) if(c >= 'A' && c <= 'Z') c += 32;
    return s;
}

// the path as it is written on the disk : the shaders say ShaderStructures/ShaderStructure.h , the folder is shaderStructures , and the editor would open the same file twice
static std::string realPath(const std::string& path)
{
    static std::unordered_map<std::string , std::string> cache;
    const std::string k = keyOf(path);
    if(const auto it = cache.find(k); it != cache.end()) return it->second;

    std::string r = slashes(narrow(fs::path(wide(path)).lexically_normal().wstring()));
    const HANDLE h = CreateFileW(wide(path).c_str() , 0 , FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE , nullptr , OPEN_EXISTING , FILE_FLAG_BACKUP_SEMANTICS , nullptr);
    if(h == INVALID_HANDLE_VALUE) return r;
    wchar_t b[1024];
    const DWORD n = GetFinalPathNameByHandleW(h , b , 1024 , FILE_NAME_NORMALIZED);
    CloseHandle(h);
    if(n > 4 && n < 1024)
    {
        const std::string full = slashes(narrow(std::wstring(b + 4 , n - 4)));
        // a link or a substituted drive would lead to another path : only the case of the letters is taken
        if(keyOf(full) == k) r = full;
    }
    return cache[k] = r;
}

struct Source
{
    std::string path;
    std::shared_ptr<std::vector<std::string>> lines;
    std::vector<std::string> includes;      // as they are written
    bool once{};
    bool entry{};                           // has [shader(...)] or [numthreads(...)]
    bool stage{};                           // has [shader(...)]
};

struct Cached { fs::file_time_type time; uintmax_t size{}; std::shared_ptr<Source> source; };

static std::unordered_map<std::string , std::shared_ptr<Source>> g_overlay;
static std::unordered_map<std::string , Cached> g_disk;
static std::vector<std::string> g_includeDirs;
static std::string g_standaloneHeader;
static std::string g_project;              // the search of an #include does not leave this folder

// the name of an #include of the line , the comments are the job of the caller
static bool includeOf(const std::string& l , std::string& name)
{
    size_t i = l.find_first_not_of(" \t");
    if(i == std::string::npos || l[i] != '#') return false;
    i = l.find_first_not_of(" \t" , i + 1);
    if(i == std::string::npos || l.compare(i , 7 , "include") != 0) return false;
    i = l.find_first_not_of(" \t" , i + 7);
    if(i == std::string::npos || (l[i] != '"' && l[i] != '<')) return false;
    const size_t e = l.find(l[i] == '"' ? '"' : '>' , i + 1);
    if(e == std::string::npos) return false;
    name = l.substr(i + 1 , e - i - 1);
    return true;
}

// is the end of the line inside of a block comment
static bool commentAfter(const std::string& l , bool in)
{
    bool str = false;
    for(size_t i = 0 ; i < l.size() ; i++)
    {
        if(in){ if(l[i] == '*' && i + 1 < l.size() && l[i + 1] == '/'){ in = false; i++; } continue; }
        if(str){ if(l[i] == '\\') i++; else if(l[i] == '"') str = false; continue; }
        if(l[i] == '"') str = true;
        else if(l[i] == '/' && i + 1 < l.size())
        {
            if(l[i + 1] == '/') break;
            if(l[i + 1] == '*'){ in = true; i++; }
        }
    }
    return in;
}

static std::shared_ptr<Source> makeSource(const std::string& path , const std::string& text)
{
    auto s = std::make_shared<Source>();
    s->path = realPath(path);
    s->lines = std::make_shared<std::vector<std::string>>();
    size_t at = (text.size() >= 3 && (unsigned char)text[0] == 0xEF) ? 3 : 0;
    bool in = false;
    while(at <= text.size())
    {
        size_t e = text.find('\n' , at);
        if(e == std::string::npos) e = text.size();
        std::string l = text.substr(at , e - at);
        if(!l.empty() && l.back() == '\r') l.pop_back();
        if(!in)
        {
            std::string name;
            if(includeOf(l , name)) s->includes.push_back(name);
            const std::string t = trim(l);
            if(t.rfind("#pragma once" , 0) == 0) s->once = true;
            if(t.find("[shader(") != std::string::npos && t.rfind("//" , 0) != 0) s->entry = s->stage = true;
            if(t.find("[numthreads") != std::string::npos && t.rfind("//" , 0) != 0) s->entry = true;
        }
        in = commentAfter(l , in);
        s->lines->push_back(std::move(l));
        at = e + 1;
    }
    return s;
}

static std::shared_ptr<Source> load(const std::string& path)
{
    const std::string k = keyOf(path);
    if(const auto it = g_overlay.find(k); it != g_overlay.end()) return it->second;

    std::error_code ec;
    const fs::path p(wide(path));
    const auto time = fs::last_write_time(p , ec);
    if(ec || !fs::is_regular_file(p , ec)) return nullptr;
    const auto size = fs::file_size(p , ec);

    Cached& c = g_disk[k];
    if(c.source && c.time == time && c.size == size) return c.source;

    std::ifstream f(p , std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    c.time = time;
    c.size = size;
    c.source = makeSource(path , s.str());
    return c.source;
}

// ---------------------------------------------------------------- the search without a folder : up from the file , then the whole project

static const std::set<std::wstring> SHADER_FILES = {L".hlsl" , L".hlsli" , L".h" , L".fx" , L".fxh" , L".inc" , L".ush" , L".usf"};

static std::wstring lower(std::wstring s){ for(wchar_t& c : s) if(c >= L'A' && c <= L'Z') c += 32; return s; }

static bool skipDir(const std::wstring& name)
{
    static const std::set<std::wstring> skip = {L"node_modules" , L"build" , L"out" , L"bin" , L"obj" , L"target" , L"models" , L"textures" , L"cmakefiles" , L"__pycache__"};
    const std::wstring n = lower(name);
    return n.empty() || n[0] == L'.' || skip.contains(n) || n.rfind(L"cmake-build" , 0) == 0;
}

static std::vector<std::string> shaderFiles(const std::string& dir , const size_t limit = 20000)
{
    std::vector<std::string> r;
    std::error_code ec;
    for(auto it = fs::recursive_directory_iterator(fs::path(wide(dir)) , fs::directory_options::skip_permission_denied , ec); !ec && it != fs::recursive_directory_iterator() && r.size() < limit; it.increment(ec))
    {
        std::error_code e;
        if(it->is_directory(e)){ if(skipDir(it->path().filename().wstring())) it.disable_recursion_pending(); }
        else if(SHADER_FILES.contains(lower(it->path().extension().wstring()))) r.push_back(slashes(narrow(it->path().wstring())));
    }
    return r;
}

using Clock = std::chrono::steady_clock;

static const std::vector<std::string>& projectFiles()
{
    static std::vector<std::string> files;
    static std::string of;
    static Clock::time_point time;
    if(of != g_project || Clock::now() - time > std::chrono::seconds(3))
    {
        files = g_project.empty() ? std::vector<std::string>{} : shaderFiles(g_project);
        of = g_project;
        time = Clock::now();
    }
    return files;
}

static std::string search(const std::string& from , const std::string& name)
{
    struct Known { std::string path; Clock::time_point time; };
    static std::unordered_map<std::string , Known> cache;
    const fs::path dir = fs::path(wide(from)).parent_path();
    const std::string ck = g_project + "|" + keyOf(narrow(dir.wstring())) + "|" + name;
    if(const auto it = cache.find(ck); it != cache.end() && Clock::now() - it->second.time < std::chrono::seconds(3))
        if(std::error_code ec; it->second.path.empty() || fs::is_regular_file(fs::path(wide(it->second.path)) , ec)) return it->second.path;

    std::string n = slashes(name) , found;
    while(n.rfind("./" , 0) == 0 || n.rfind("../" , 0) == 0) n = n.substr(n.find('/') + 1);
    const std::string top = keyOf(g_project);

    // up from the file that asks : its folder , then the folders above , with their usual include folders
    for(fs::path d = dir; !n.empty() && !g_project.empty() && found.empty(); d = d.parent_path())
    {
        const std::string k = keyOf(narrow(d.wstring()));
        if(k.rfind(top , 0) != 0) break;
        for(const wchar_t* s : {L"" , L"include" , L"Include" , L"inc" , L"shaders" , L"Shaders" , L"src"})
        {
            const fs::path p = (d / s / wide(n)).lexically_normal();
            std::error_code ec;
            if(fs::is_regular_file(p , ec)){ found = slashes(narrow(p.wstring())); break; }
        }
        if(k == top || d == d.parent_path()) break;
    }
    // anywhere in the project : the file whose path ends with the name , the nearest one to the file that asks
    if(found.empty() && !n.empty())
    {
        const std::string tail = "/" + keyOf(n) , here = keyOf(narrow(dir.wstring())) + "/";
        size_t best = 0;
        for(const std::string& f : projectFiles())
        {
            const std::string k = keyOf(f);
            if(k.size() < tail.size() || k.compare(k.size() - tail.size() , tail.size() , tail) != 0) continue;
            size_t same = 0;
            while(same < k.size() && same < here.size() && k[same] == here[same]) same++;
            // the same start of the path first , then the shorter way
            const size_t score = same * 4096 + (4095 - std::min<size_t>(k.size() , 4095));
            if(found.empty() || score > best){ best = score; found = f; }
        }
    }
    if(cache.size() > 4096) cache.clear();
    cache[ck] = {found , Clock::now()};
    return found;
}

// remote : only the search has found it , a compiler with these include folders will not
static std::string resolve(const std::string& from , const std::string& name , bool* remote = nullptr)
{
    if(remote) *remote = false;
    const auto exists = [](const std::string& p) -> bool
    {
        std::error_code ec;
        return g_overlay.contains(keyOf(p)) || fs::is_regular_file(fs::path(wide(p)) , ec);
    };
    const fs::path n(wide(name));
    if(n.is_absolute()) return exists(name) ? slashes(name) : std::string{};
    std::vector<std::string> dirs{narrow(fs::path(wide(from)).parent_path().wstring())};
    dirs.insert(dirs.end() , g_includeDirs.begin() , g_includeDirs.end());
    for(const std::string& d : dirs)
    {
        const std::string p = slashes(narrow((fs::path(wide(d)) / n).lexically_normal().wstring()));
        if(exists(p)) return p;
    }
    const std::string p = search(from , name);
    if(remote) *remote = !p.empty();
    return p;
}

// ---------------------------------------------------------------------------------------------------------------- the flat text

struct Flat
{
    std::vector<std::string> lines;
    std::vector<std::pair<uint32_t , uint32_t>> map;    // the line of the flat text -> ( file , line ) , file = -1 : made here
    std::vector<std::string> files , keys;
    struct Far { uint32_t file , line; std::string name , path; };
    std::vector<Far> remote;                               // the #include that only the search has found
    std::string text;

    void add(const std::string& l , const uint32_t file , const uint32_t line){ lines.push_back(l); map.emplace_back(file , line); }

    void finish()
    {
        size_t n = 0;
        for(const auto& l : lines) n += l.size() + 1;
        text.clear();
        text.reserve(n);
        for(const auto& l : lines){ text += l; text += '\n'; }
    }

    // the first place of the line of a file in the flat text , -1 : it is not there
    int find(const std::string& path , const uint32_t line) const
    {
        const std::string k = keyOf(path);
        for(uint32_t f = 0 ; f < keys.size() ; f++)
        {
            if(keys[f] != k) continue;
            for(size_t i = 0 ; i < map.size() ; i++) if(map[i].first == f && map[i].second == line) return (int)i;
        }
        return -1;
    }

    size_t offset(const int line) const { size_t o = 0; for(int i = 0 ; i < line ; i++) o += lines[i].size() + 1; return o; }
};

struct Flattener
{
    Flat& out;
    std::unordered_set<std::string> seen;
    std::vector<std::string> stack;
    int guards{};
    int depth{};        // of #if

    void expand(const std::shared_ptr<Source>& s)
    {
        const std::string k = keyOf(s->path);
        uint32_t id = 0;
        while(id < out.keys.size() && out.keys[id] != k) id++;
        if(id == out.keys.size()){ out.keys.push_back(k); out.files.push_back(s->path); }
        stack.push_back(k);

        // #pragma once means nothing in the flat text : a guard of its own does the same , also when the first #include is in an inactive #if
        std::string guard;
        if(s->once)
        {
            if(depth == 0) seen.insert(k);
            guard = "MOX_FLAT_ONCE_" + std::to_string(std::hash<std::string>{}(k));
            out.add("#ifndef " + guard , -1 , 0);
            out.add("#define " + guard , -1 , 0);
        }

        bool in = false;
        const auto& lines = *s->lines;
        for(uint32_t i = 0 ; i < lines.size() ; i++)
        {
            const std::string& l = lines[i];
            const std::string t = in ? std::string{} : trim(l);
            std::string name;
            if(!t.empty() && t[0] == '#')
            {
                const size_t w = t.find_first_not_of("# \t");
                const std::string d = w == std::string::npos ? std::string{} : t.substr(w , 5);
                if(d.rfind("if" , 0) == 0) depth++;
                else if(d == "endif") depth--;

                if(t.rfind("#pragma once" , 0) == 0){ out.add("" , id , i); continue; }
                if(includeOf(l , name))
                {
                    in = commentAfter(l , in);
                    bool remote = false;
                    const std::string p = resolve(s->path , name , &remote);
                    if(remote) out.remote.push_back({id , i , name , p});
                    const std::shared_ptr<Source> child = p.empty() ? nullptr : load(p);
                    // an error only when the line is active : shaderStructure.h has the glm of C++ under #ifdef __cplusplus
                    if(!child){ out.add("#error file not found -> " + name , id , i); continue; }
                    out.add("" , id , i);
                    const std::string ck = keyOf(child->path);
                    if(seen.contains(ck) || std::find(stack.begin() , stack.end() , ck) != stack.end() || stack.size() > 64) continue;
                    expand(child);
                    continue;
                }
            }
            in = commentAfter(l , in);
            out.add(l , id , i);
        }
        if(s->once) out.add("#endif" , -1 , 0);
        stack.pop_back();
    }
};

static std::string includeGuardOf(const Source& s)
{
    // #if defined(MOX_X_INCLUDED) : the macro of the set of a SourceCluster
    for(const std::string& l : *s.lines)
    {
        const size_t d = l.find("defined");
        if(d == std::string::npos) continue;
        for(size_t a = l.find("MOX_" , d); a != std::string::npos; a = l.find("MOX_" , a + 4))
        {
            size_t e = a;
            while(e < l.size() && isId(l[e])) e++;
            const std::string n = l.substr(a , e - a);
            if(n.size() > 9 && n.compare(n.size() - 9 , 9 , "_INCLUDED") == 0) return n;
        }
    }
    return {};
}

static std::shared_ptr<Flat> flatten(const std::string& root , const bool prelude)
{
    auto f = std::make_shared<Flat>();
    const auto s = load(root);
    if(!s) return nullptr;
    if(prelude) f->add(std::string(PRELUDE , strlen(PRELUDE) - 1) , -1 , 0);

    Flattener w{*f};
    // a header that no shader includes yet : it gets what a shader would give it
    if(const std::string guard = s->entry ? std::string{} : includeGuardOf(*s); !guard.empty())
    {
        if(!g_standaloneHeader.empty())
            if(const auto h = load(g_standaloneHeader); h && keyOf(h->path) != keyOf(s->path)) w.expand(h);
        f->add("#define " + guard + " 0" , -1 , 0);
    }
    w.expand(s);
    // a file without an entry is compiled alone : SPIR-V without an entry point is invalid
    if(!prelude && !s->entry) f->add("[shader(\"compute\")][numthreads(1 , 1 , 1)] void mox_flat_main(){}" , -1 , 0);
    f->finish();
    return f;
}

// ---------------------------------------------------------------------------------------------------------------- the shaders that include a header

static std::vector<std::string> includers(const std::string& file , const std::vector<std::string>& dirs)
{
    std::unordered_map<std::string , std::vector<std::string>> parents;
    std::unordered_map<std::string , std::shared_ptr<Source>> all;
    for(const std::string& d : dirs)
    {
        for(const std::string& p : shaderFiles(d))
        {
            const auto s = load(p);
            if(!s) continue;
            const std::string k = keyOf(p);
            if(!all.emplace(k , s).second) continue;
            for(const std::string& i : s->includes) if(const std::string r = resolve(p , i); !r.empty()) parents[keyOf(r)].push_back(k);
        }
    }
    std::vector<std::string> r , queue{keyOf(file)};
    std::unordered_set<std::string> done{queue[0]};
    for(size_t q = 0 ; q < queue.size() ; q++)
    {
        const auto it = parents.find(queue[q]);
        if(it == parents.end()) continue;
        for(const std::string& p : it->second)
        {
            if(!done.insert(p).second) continue;
            queue.push_back(p);
            if(const auto s = all.find(p); s != all.end() && s->second->entry) r.push_back(s->second->path);
        }
    }
    std::sort(r.begin() , r.end());
    return r;
}

// ---------------------------------------------------------------------------------------------------------------- DXC

static Com<IDxcIntelliSense> g_sense;
static Com<IDxcIndex> g_index;
static Com<IDxcCompiler3> g_compiler;
static std::vector<std::string> g_senseArgs;

struct Unit { std::shared_ptr<Flat> flat; Com<IDxcTranslationUnit> tu; uint64_t used{}; };

static std::map<std::string , Unit> g_units;
static uint64_t g_clock = 0;

static Com<IDxcUnsavedFile> unsaved(const std::string& text)
{
    Com<IDxcUnsavedFile> u;
    g_sense->CreateUnsavedFile(FLAT , text.c_str() , (unsigned)text.size() , u.out());
    return u;
}

static Com<IDxcTranslationUnit> parseText(const std::string& text)
{
    Com<IDxcTranslationUnit> tu;
    Com<IDxcUnsavedFile> u = unsaved(text);
    std::vector<const char*> a;
    for(const auto& s : g_senseArgs) a.push_back(s.c_str());
    DxcTranslationUnitFlags flags{};
    g_sense->GetDefaultEditingTUOptions(&flags);
    flags = (DxcTranslationUnitFlags)(flags | DxcTranslationUnitFlags_DetailedPreprocessingRecord);
    g_index->ParseTranslationUnit(FLAT , a.data() , (int)a.size() , &u.p , 1 , flags , tu.out());
    return tu;
}

// the parsed shader . fresh = false : a completion brings its own text , so any unit of the shader is good
static Unit* unitOf(const std::string& root , const std::shared_ptr<Flat>& flat)
{
    Unit& u = g_units[keyOf(root)];
    u.used = ++g_clock;
    if(!u.tu || u.flat->text != flat->text)
    {
        u.tu = parseText(flat->text);
        u.flat = flat;
    }
    if(g_units.size() > 8)
    {
        auto old = g_units.begin();
        for(auto it = g_units.begin(); it != g_units.end(); ++it) if(it->second.used < old->second.used) old = it;
        g_units.erase(old);
    }
    const auto it = g_units.find(keyOf(root));
    return it->second.tu ? &it->second : nullptr;
}

static bool place(IDxcSourceLocation* l , unsigned& line , unsigned& col , unsigned* offset = nullptr)
{
    if(!l) return false;
    BOOL null = FALSE;
    l->IsNull(&null);
    if(null) return false;
    Com<IDxcFile> f;
    unsigned o = 0;
    l->GetSpellingLocation(f.out() , &line , &col , &o);
    if(offset) *offset = o;
    return (bool)f && line > 0;
}

static Com<IDxcCursor> cursorAt(IDxcTranslationUnit* tu , const unsigned line , const unsigned col)
{
    Com<IDxcFile> f;
    Com<IDxcSourceLocation> l;
    Com<IDxcCursor> c;
    tu->GetFile(FLAT , f.out());
    if(f) tu->GetLocation(f.p , line , col , l.out());
    if(l) tu->GetCursorForLocation(l.p , c.out());
    return c;
}

static std::string typeOf(IDxcCursor* c)
{
    Com<IDxcType> t;
    LPSTR s{};
    c->GetCursorType(t.out());
    if(t) t->GetSpelling(&s);
    return take(s);
}

static std::string nameOf(IDxcCursor* c){ LPSTR s{}; c->GetSpelling(&s); return take(s); }

static DxcCursorKind kindOf(IDxcCursor* c){ DxcCursorKind k{}; c->GetKind(&k); return k; }

static std::vector<Com<IDxcCursor>> children(IDxcCursor* c , const unsigned top = 100000)
{
    unsigned n = 0;
    IDxcCursor** a{};
    std::vector<Com<IDxcCursor>> r;
    c->GetChildren(0 , top , &n , &a);
    for(unsigned i = 0 ; i < n ; i++){ Com<IDxcCursor> x; x.p = a[i]; r.push_back(std::move(x)); }
    if(a) CoTaskMemFree(a);
    return r;
}

// ---------------------------------------------------------------------------------------------------------------- completion

struct Item { std::string name , result , signature; int kind{}; };

static std::vector<Item> completeText(IDxcTranslationUnit* tu , const std::string& text , const unsigned line , const unsigned col)
{
    std::vector<Item> r;
    Com<IDxcUnsavedFile> u = unsaved(text);
    Com<IDxcCodeCompleteResults> res;
    tu->CodeCompleteAt(FLAT , line , col , &u.p , 1 , DxcCodeCompleteFlags_IncludeMacros , res.out());
    unsigned n = 0;
    if(res) res->GetNumResults(&n);
    for(unsigned i = 0 ; i < n ; i++)
    {
        Com<IDxcCompletionResult> c;
        Com<IDxcCompletionString> s;
        res->GetResultAt(i , c.out());
        if(c) c->GetCompletionString(s.out());
        if(!s) continue;
        Item it;
        DxcCursorKind k{};
        c->GetCursorKind(&k);
        it.kind = (int)k;
        unsigned m = 0;
        s->GetNumCompletionChunks(&m);
        for(unsigned j = 0 ; j < m ; j++)
        {
            DxcCompletionChunkKind ck{};
            LPSTR t{};
            s->GetCompletionChunkKind(j , &ck);
            s->GetCompletionChunkText(j , &t);
            const std::string x = take(t);
            if(ck == DxcCompletionChunk_ResultType) it.result = x;
            else
            {
                if(ck == DxcCompletionChunk_TypedText) it.name = x;
                it.signature += x;
                if(ck == DxcCompletionChunk_Comma && (x.empty() || x.back() != ' ')) it.signature += ' ';
            }
        }
        // what DXC has inside of its own types , and the half of a flat text
        if(it.name.empty() || it.name == "h" || it.name[0] == '~' || it.name[0] == '.' || it.name.rfind("operator" , 0) == 0 || it.name.rfind("MOX_FLAT_ONCE_" , 0) == 0 || it.name == "mox_flat_make") continue;
        r.push_back(std::move(it));
    }
    return r;
}

// the start of the expression that ends right before `end` : a . b[i] . f(x) , a::b
static size_t exprStart(const std::string& t , const size_t end)
{
    size_t i = end;
    const auto skip = [&]{ while(i > 0 && isspace((unsigned char)t[i - 1])) i--; };
    while(true)
    {
        skip();
        bool any = false;
        while(i > 0 && (t[i - 1] == ']' || t[i - 1] == ')'))
        {
            int d = 0;
            do
            {
                i--;
                if(t[i] == ']' || t[i] == ')') d++;
                else if(t[i] == '[' || t[i] == '(') d--;
            }while(i > 0 && d > 0);
            any = true;
            skip();
        }
        size_t e = i;
        while(i > 0 && isId(t[i - 1])) i--;
        if(i == e && !any) return i;
        size_t b = i;
        skip();
        if(i > 0 && t[i - 1] == '.'){ i--; continue; }
        if(i > 1 && t[i - 1] == ':' && t[i - 2] == ':'){ i -= 2; continue; }
        return b;
    }
}

// the type of the expression [start , end) : the statement around it is replaced by the expression alone , so its errors do not hide the type
static std::string exprType(const std::string& t , const size_t start , const size_t end)
{
    size_t s = start;
    while(s > 0 && t[s - 1] != ';' && t[s - 1] != '{' && t[s - 1] != '}' && t[s - 1] != '\n') s--;
    // a statement over several lines : go up until a line that ends a statement
    while(s > 1 && t[s - 1] == '\n')
    {
        size_t e = s - 1;
        while(e > 0 && isspace((unsigned char)t[e - 1])) e--;
        if(e == 0 || t[e - 1] == ';' || t[e - 1] == '{' || t[e - 1] == '}' || t[e - 1] == ')' || t[e - 1] == ']' || t[e - 1] == ':') break;
        size_t b = t.rfind('\n' , e - 1);
        b = b == std::string::npos ? 0 : b + 1;
        // a comment or a directive before the statement
        const std::string l = trim(t.substr(b , e - b));
        if(l.find("//") != std::string::npos || (!l.empty() && l[0] == '#')) break;
        s = b;
    }
    const std::string expr = t.substr(start , end - start);
    const std::string text = t.substr(0 , s) + expr + ";\n}\n}\n}\n";
    const size_t at = s + expr.find_last_not_of(" \t\r\n");
    unsigned line = 1 , col = 1;
    for(size_t i = 0 ; i < at ; i++){ if(text[i] == '\n'){ line++; col = 1; } else col++; }
    const auto tu = parseText(text);
    if(!tu) return {};
    const auto c = cursorAt(tu.p , line , col);
    return c ? typeOf(c.p) : std::string{};
}

static std::string plain(std::string t)
{
    for(const char* q : {"const " , "volatile " , "row_major " , "column_major "}) while(t.rfind(q , 0) == 0) t = t.substr(strlen(q));
    while(!t.empty() && (t.back() == '&' || t.back() == ' ')) t.pop_back();
    const size_t r = t.find(" &");
    if(r != std::string::npos) t = t.substr(0 , r);
    return t;
}

static void swizzles(const std::string& type , std::vector<Item>& r)
{
    static const std::set<std::string> scalars = {"float" , "half" , "double" , "int" , "uint" , "bool" , "min16float" , "min16int" , "min16uint" , "min10float" , "min12int" , "float16_t" , "float32_t" , "float64_t" , "int16_t" , "uint16_t" , "int32_t" , "uint32_t" , "int64_t" , "uint64_t" , "unsigned int"};
    const std::string t = plain(type);
    std::string base;
    int n = 0 , rows = 0;
    if(scalars.contains(t)){ base = t; n = 1; }
    else if(t.rfind("vector<" , 0) == 0)
    {
        const size_t c = t.rfind(',');
        base = plain(t.substr(7 , c - 7));
        n = atoi(t.c_str() + c + 1);
    }
    else if(t.rfind("matrix<" , 0) == 0)
    {
        const size_t b = t.rfind(',') , a = t.rfind(',' , b - 1);
        base = t.substr(7 , a - 7);
        rows = atoi(t.c_str() + a + 1);
        n = atoi(t.c_str() + b + 1);
    }
    else if(t.size() > 3 && t[t.size() - 2] == 'x' && scalars.contains(t.substr(0 , t.size() - 3))){ base = t.substr(0 , t.size() - 3); rows = t[t.size() - 3] - '0'; n = t.back() - '0'; }
    else if(t.size() > 1 && scalars.contains(t.substr(0 , t.size() - 1))){ base = t.substr(0 , t.size() - 1); n = t.back() - '0'; }
    if(n < 1 || n > 4 || rows > 4) return;

    if(rows > 0)
    {
        for(int y = 0 ; y < rows ; y++) for(int x = 0 ; x < n ; x++) r.push_back({"_m" + std::to_string(y) + std::to_string(x) , base , {} , 6});
        return;
    }
    const auto add = [&](const std::string& s){ r.push_back({s , s.size() == 1 ? base : base + std::to_string(s.size()) , {} , 6}); };
    for(const std::string set : {std::string("xyzw") , std::string("rgba")})
    {
        for(int i = 0 ; i < n ; i++) add(set.substr(i , 1));
        for(int len = 2 ; len <= n ; len++) for(int i = 0 ; i + len <= n ; i++) add(set.substr(i , len));
        if(n >= 3) add(set.substr(0 , 1) + set.substr(2 , 1));
        for(int len = 2 ; len <= 4 ; len++) add(std::string(len , set[0]));
        if(n == 1) break;
    }
}

struct Request { std::string root , file; uint32_t line{} , col{}; };

struct Located { std::shared_ptr<Flat> flat; Unit* unit{}; int line{-1}; };

static Located locate(const Request& q)
{
    Located r;
    r.flat = flatten(q.root , true);
    if(!r.flat) return r;
    r.line = r.flat->find(q.file , q.line);
    if(r.line >= 0) r.unit = unitOf(q.root , r.flat);
    return r;
}

static std::vector<Item> completeAt(const Request& q , std::string* typeName = nullptr)
{
    const auto flat = flatten(q.root , true);
    if(!flat) return {};
    const int line = flat->find(q.file , q.line);
    if(line < 0) return {};

    Unit& cached = g_units[keyOf(q.root)];
    cached.used = ++g_clock;
    if(!cached.tu){ cached.tu = parseText(flat->text); cached.flat = flat; }
    if(!cached.tu) return {};

    const std::string& t = flat->text;
    // the half of a word is not given to DXC : it answers for the start of the word
    const std::string& l = flat->lines[line];
    size_t col = std::min<size_t>(q.col , l.size());
    while(col > 0 && isId(l[col - 1])) col--;
    const size_t at = flat->offset(line) + col;
    std::vector<Item> r = completeText(cached.tu.p , t , line + 1 , (unsigned)col + 1);

    size_t dot = at;
    while(dot > 0 && isspace((unsigned char)t[dot - 1])) dot--;
    if(dot == 0 || t[dot - 1] != '.') return r;
    dot--;

    const size_t start = exprStart(t , dot);
    if(start >= dot) return r;
    // a number : 1. is not a member
    if(isdigit((unsigned char)t[start])) return {};

    // the fields of ConstantBuffer<T> , the swizzles and the parameter of a template are unknown to the completion of DXC
    const std::string full = exprType(t , start , dot);
    const std::string type = plain(full);
    if(typeName) *typeName = type;
    // the members of a value of this type , whatever the expression is
    const auto membersOf = [&](const std::string& name)
    {
        const std::string make = "mox_flat_make<" + name + " >()";
        const std::string text = t.substr(0 , start) + make + t.substr(dot);
        unsigned l = 1 , c = 1;
        const size_t end = start + make.size() + 1;
        for(size_t i = 0 ; i < end ; i++){ if(text[i] == '\n'){ l++; c = 1; } else c++; }
        return completeText(cached.tu.p , text , l , c);
    };
    if(!r.empty())
    {
        // clang hides the methods of a const object , HLSL lets them be called
        const auto is = [&](const int a , const int b){ return std::any_of(r.begin() , r.end() , [&](const Item& i){ return i.kind == a || i.kind == b; }); };
        if(full.rfind("const " , 0) == 0 || (!type.empty() && is(DxcCursor_StructDecl , DxcCursor_ClassDecl) && !is(DxcCursor_CXXMethod , DxcCursor_FunctionTemplate)))
        {
            std::set<std::string> have;
            for(const Item& i : r) have.insert(i.signature);
            for(Item& i : membersOf(type)) if(!have.contains(i.signature)) r.push_back(std::move(i));
        }
        return r;
    }
    // inside of a template the flags are not known yet
    if(type.rfind("RayQuery<" , 0) == 0) return membersOf("RayQuery<0>");
    for(const char* w : {"ConstantBuffer<" , "TextureBuffer<" , "vk::BufferPointer<"})
    {
        if(type.rfind(w , 0) != 0) continue;
        const std::string inner = type.substr(strlen(w) , type.rfind('>') - strlen(w));
        return membersOf(inner);
    }
    swizzles(type , r);
    return r;
}

// ---------------------------------------------------------------------------------------------------------------- answers

static std::string mapped(const Flat& f , const unsigned line , const unsigned col)
{
    if(line == 0 || line > f.map.size() || f.map[line - 1].first == uint32_t(-1)) return {};
    const auto [file , l] = f.map[line - 1];
    return "\"file\":" + json(f.files[file]) + ",\"line\":" + std::to_string(l) + ",\"col\":" + std::to_string(col ? col - 1 : 0);
}

static std::string filesJson(const Flat& f)
{
    std::string r = "[";
    for(size_t i = 0 ; i < f.files.size() ; i++) r += (i ? "," : "") + json(f.files[i]);
    return r + "]";
}

static std::string cmdLive(const std::string& root)
{
    const auto flat = flatten(root , true);
    if(!flat) return "null";
    Unit* u = unitOf(root , flat);
    if(!u) return "null";

    std::string diags;
    unsigned n = 0;
    u->tu->GetNumDiagnostics(&n);
    int errors = 0;
    for(unsigned i = 0 ; i < n && errors < 200 ; i++)
    {
        Com<IDxcDiagnostic> d;
        u->tu->GetDiagnostic(i , d.out());
        DxcDiagnosticSeverity s{};
        d->GetSeverity(&s);
        if((int)s < 3) continue;
        // IDxcDiagnostic::GetLocation crashes on an error , so the place is taken from the text : flat.hlsl:12:5: message
        LPSTR m{};
        d->FormatDiagnostic((DxcDiagnosticDisplayOptions)3 , &m);
        const std::string text = take(m);
        int line = 0 , col = 0 , used = 0;
        const size_t prefix = strlen(FLAT) + 1;
        if(text.size() <= prefix || sscanf(text.c_str() + prefix , "%d:%d: %n" , &line , &col , &used) != 2) continue;
        const std::string at = mapped(*flat , line , col);
        // the IntelliSense of DXC does not know the two heaps , the compiler does
        if(at.empty() || text.find("identifier 'ResourceDescriptorHeap'") != std::string::npos || text.find("identifier 'SamplerDescriptorHeap'") != std::string::npos) continue;
        diags += (diags.empty() ? "" : ",") + ("{" + at) + ",\"severity\":" + std::to_string((int)s) + ",\"message\":" + json(text.substr(prefix + used)) + "}";
        errors++;
    }

    // what the preprocessor has cut out
    std::string skipped;
    Com<IDxcFile> f;
    u->tu->GetFile(FLAT , f.out());
    unsigned c = 0;
    IDxcSourceRange** ranges{};
    if(f) u->tu->GetSkippedRanges(f.p , &c , &ranges);
    for(unsigned i = 0 ; i < c ; i++)
    {
        Com<IDxcSourceRange> r;
        r.p = ranges[i];
        Com<IDxcSourceLocation> a , b;
        r->GetStart(a.out());
        r->GetEnd(b.out());
        unsigned l0 = 0 , l1 = 0 , x = 0;
        if(!place(a.p , l0 , x) || !place(b.p , l1 , x)) continue;
        // the lines between the two directives , split where the file changes
        for(unsigned l = l0 + 1 ; l < l1 ;)
        {
            const auto [file , first] = flat->map[l - 1];
            unsigned e = l;
            while(e + 1 < l1 && flat->map[e].first == file && flat->map[e].second == flat->map[e - 1].second + 1) e++;
            if(file != uint32_t(-1))
                skipped += (skipped.empty() ? "" : ",") + ("{\"file\":" + json(flat->files[file])) + ",\"start\":" + std::to_string(first) + ",\"end\":" + std::to_string(flat->map[e - 1].second) + "}";
            l = e + 1;
        }
    }
    if(ranges) CoTaskMemFree(ranges);

    std::string remote;
    for(const auto& x : flat->remote)
        remote += (remote.empty() ? "" : ",") + ("{\"file\":" + json(flat->files[x.file])) + ",\"line\":" + std::to_string(x.line) + ",\"name\":" + json(x.name) + ",\"path\":" + json(realPath(x.path)) + "}";
    return "{\"diags\":[" + diags + "],\"files\":" + filesJson(*flat) + ",\"skipped\":[" + skipped + "],\"far\":[" + remote + "]}";
}

static std::string itemsJson(const std::vector<Item>& items)
{
    std::string r = "[";
    for(const Item& i : items)
        r += (r.size() > 1 ? "," : "") + ("{\"name\":" + json(i.name)) + ",\"kind\":" + std::to_string(i.kind) + ",\"type\":" + json(i.result) + ",\"sig\":" + json(i.signature) + "}";
    return r + "]";
}

// the text of the declaration : the comment above it , then the lines up to ; or {
static std::string declaration(const Flat& f , const unsigned line , std::string& comment , const bool body)
{
    std::string r;
    int depth = 0;
    for(size_t i = line - 1 ; i < f.lines.size() && i < line + 60 ; i++)
    {
        const std::string& l = f.lines[i];
        bool stop = false;
        size_t cut = l.size();
        for(size_t c = 0 ; c < l.size() ; c++)
        {
            if(l[c] == '/' && c + 1 < l.size() && l[c + 1] == '/') break;
            if(l[c] == '{')
            {
                if(!body){ cut = c; stop = true; break; }
                depth++;
            }
            else if(l[c] == '}'){ if(--depth <= 0){ cut = c + 1; stop = true; break; } }
            else if(l[c] == ';' && depth <= 0){ cut = c + 1; stop = true; break; }
        }
        r += l.substr(0 , cut) + "\n";
        if(stop) break;
        if(!body && i > line + 12) break;
    }
    std::vector<std::string> c;
    for(int i = (int)line - 2 ; i >= 0 && c.size() < 12 ; i--)
    {
        const std::string l = trim(f.lines[i]);
        if(l.rfind("//" , 0) != 0) break;
        c.push_back(trim(l.substr(l.find_first_not_of('/') == std::string::npos ? l.size() : l.find_first_not_of('/'))));
    }
    for(auto it = c.rbegin(); it != c.rend(); ++it) comment += *it + "\n";
    return r;
}

static std::string cmdCursor(const Request& q)
{
    const Located at = locate(q);
    if(!at.unit) return "null";
    const std::string& l = at.flat->lines[at.line];
    size_t a = std::min<size_t>(q.col , l.size()) , b = a;
    while(a > 0 && isId(l[a - 1])) a--;
    while(b < l.size() && isId(l[b])) b++;
    if(a == b) return "null";
    const std::string word = l.substr(a , b - a);

    // a macro : the last #define above
    for(int i = at.line ; i >= 0 ; i--)
    {
        const std::string t = trim(at.flat->lines[i]);
        if(t.empty() || t[0] != '#') continue;
        const size_t d = t.find_first_not_of("# \t");
        if(d == std::string::npos || t.compare(d , 6 , "define") != 0) continue;
        const size_t n = t.find_first_not_of(" \t" , d + 6);
        if(n == std::string::npos || t.compare(n , word.size() , word) != 0 || (n + word.size() < t.size() && isId(t[n + word.size()]))) continue;
        std::string text = t;
        for(int k = i ; !text.empty() && text.back() == '\\' && k + 1 < (int)at.flat->lines.size() && k < i + 20 ; k++) text += "\n" + at.flat->lines[k + 1];
        const std::string where = mapped(*at.flat , i + 1 , (unsigned)at.flat->lines[i].find(word) + 1);
        return "{\"name\":" + json(word) + ",\"type\":\"\",\"macro\":true,\"decl\":" + json(text) + ",\"comment\":\"\"" + (where.empty() ? "" : "," + where) + "}";
    }

    const auto c = cursorAt(at.unit->tu.p , at.line + 1 , (unsigned)a + 1);
    if(!c) return "null";
    std::string type = typeOf(c.p);
    Com<IDxcCursor> ref;
    c->GetReferencedCursor(ref.out());
    IDxcCursor* target = c.p;
    if(ref)
    {
        BOOL null = FALSE;
        ref->IsNull(&null);
        if(!null) target = ref.p;
    }
    std::string name = nameOf(target);
    if(name != word)
    {
        // the cursor of something around the word
        if(name.empty() || name.find(word) == std::string::npos) return "null";
    }
    Com<IDxcCursor> def;
    target->GetDefinitionCursor(def.out());
    Com<IDxcSourceLocation> loc;
    unsigned line = 0 , col = 0;
    if(def) def->GetLocation(loc.out());
    if(!place(loc.p , line , col)){ target->GetLocation(loc.out()); if(!place(loc.p , line , col)) line = 0; }
    if(type.empty()) type = typeOf(target);

    BSTR qs{};
    target->GetQualifiedName(TRUE , &qs);
    std::string qualified = take(qs);
    // of a function it is the whole body
    if(qualified.find_first_of("{(") != std::string::npos) qualified.clear();
    const int kind = (int)kindOf(target);
    std::string where , decl , comment;
    if(line) where = mapped(*at.flat , line , col);
    if(!where.empty()) decl = declaration(*at.flat , line , comment , kind == DxcCursor_StructDecl || kind == DxcCursor_ClassDecl || kind == DxcCursor_EnumDecl);
    return "{\"name\":" + json(name) + ",\"qualified\":" + json(qualified) + ",\"kind\":" + std::to_string(kind) + ",\"type\":" + json(type) + ",\"decl\":" + json(decl) + ",\"comment\":" + json(comment) + (where.empty() ? "" : "," + where) + "}";
}

static std::string cmdReferences(const Request& q)
{
    const Located at = locate(q);
    if(!at.unit) return "[]";
    const auto c = cursorAt(at.unit->tu.p , at.line + 1 , q.col + 1);
    if(!c) return "[]";
    Com<IDxcFile> f;
    at.unit->tu->GetFile(FLAT , f.out());
    unsigned n = 0;
    IDxcCursor** a{};
    c->FindReferencesInFile(f.p , 0 , 5000 , &n , &a);
    std::string r;
    std::set<std::string> done;
    for(unsigned i = 0 ; i < n ; i++)
    {
        Com<IDxcCursor> x;
        x.p = a[i];
        Com<IDxcSourceLocation> l;
        x->GetLocation(l.out());
        unsigned line = 0 , col = 0;
        if(!place(l.p , line , col)) continue;
        const std::string w = mapped(*at.flat , line , col);
        if(!w.empty() && done.insert(w).second) r += (r.empty() ? "{" : ",{") + w + "}";
    }
    if(a) CoTaskMemFree(a);
    return "[" + r + "]";
}

static void symbols(const Flat& f , IDxcCursor* c , const std::string& key , std::string& r , const int depth)
{
    for(const auto& x : children(c))
    {
        const int k = (int)kindOf(x.p);
        const bool scope = k == DxcCursor_Namespace || k == DxcCursor_StructDecl || k == DxcCursor_ClassDecl || k == DxcCursor_EnumDecl;
        if(!scope && k != DxcCursor_FunctionDecl && k != DxcCursor_CXXMethod && k != DxcCursor_VarDecl && k != DxcCursor_FieldDecl && k != DxcCursor_FunctionTemplate && k != DxcCursor_ClassTemplate && k != DxcCursor_TypedefDecl && k != DxcCursor_EnumConstantDecl && k != DxcCursor_TypeAliasDecl && k != DxcCursor_LinkageSpec && k != DxcCursor_UnexposedDecl) continue;
        Com<IDxcSourceRange> e;
        x->GetExtent(e.out());
        if(!e) continue;
        Com<IDxcSourceLocation> a , b , n;
        e->GetStart(a.out());
        e->GetEnd(b.out());
        x->GetLocation(n.out());
        unsigned l0 = 0 , c0 = 0 , l1 = 0 , c1 = 0 , ln = 0 , cn = 0;
        if(!place(a.p , l0 , c0) || !place(b.p , l1 , c1) || !place(n.p , ln , cn)) continue;
        if(l0 > f.map.size() || l1 > f.map.size() || f.map[ln - 1].first == uint32_t(-1) || f.keys[f.map[ln - 1].first] != key) continue;
        std::string inner;
        if(scope && depth < 4) symbols(f , x.p , key , inner , depth + 1);
        const std::string name = nameOf(x.p);
        if(name.empty()){ if(!inner.empty()) r += (r.empty() ? "" : ",") + inner; continue; }
        r += (r.empty() ? "{" : ",{") + ("\"name\":" + json(name)) + ",\"kind\":" + std::to_string(k) + ",\"type\":" + json(typeOf(x.p)) +
             ",\"range\":[" + std::to_string(f.map[l0 - 1].second) + "," + std::to_string(c0 - 1) + "," + std::to_string(f.map[l1 - 1].second) + "," + std::to_string(c1 - 1) + "]" +
             ",\"at\":[" + std::to_string(f.map[ln - 1].second) + "," + std::to_string(cn - 1) + "],\"children\":[" + inner + "]}";
    }
}

static std::string cmdSymbols(const std::string& root , const std::string& file)
{
    const auto flat = flatten(root , true);
    Unit* u = flat ? unitOf(root , flat) : nullptr;
    if(!u) return "[]";
    Com<IDxcCursor> c;
    u->tu->GetCursor(c.out());
    std::string r;
    if(c) symbols(*flat , c.p , keyOf(file) , r , 0);
    return "[" + r + "]";
}

// the names of the parameters before the arguments of the calls
static void hints(const Flat& f , IDxcCursor* c , const unsigned first , const unsigned last , std::string& r)
{
    for(const auto& x : children(c))
    {
        Com<IDxcSourceRange> e;
        x->GetExtent(e.out());
        Com<IDxcSourceLocation> a , b;
        if(!e) continue;
        e->GetStart(a.out());
        e->GetEnd(b.out());
        unsigned l0 = 0 , l1 = 0 , k = 0;
        if(!place(a.p , l0 , k) || !place(b.p , l1 , k) || l1 < first || l0 > last) continue;
        if(kindOf(x.p) == DxcCursor_CallExpr)
        {
            Com<IDxcCursor> fn;
            x->GetReferencedCursor(fn.out());
            int n = 0;
            x->GetNumArguments(&n);
            std::vector<std::string> names;
            if(fn) for(const auto& p : children(fn.p)) if(kindOf(p.p) == DxcCursor_ParmDecl) names.push_back(nameOf(p.p));
            unsigned fl = 0 , fc = 0;
            Com<IDxcSourceLocation> where;
            if(fn) fn->GetLocation(where.out());
            if(place(where.p , fl , fc))
            {
                for(int i = 0 ; i < n && i < (int)names.size() ; i++)
                {
                    Com<IDxcCursor> arg;
                    x->GetArgumentAt(i , arg.out());
                    Com<IDxcSourceRange> ae;
                    if(arg) arg->GetExtent(ae.out());
                    Com<IDxcSourceLocation> as;
                    if(ae) ae->GetStart(as.out());
                    unsigned l = 0 , col = 0;
                    if(names[i].empty() || !place(as.p , l , col) || l < first || l > last) continue;
                    const std::string& text = f.lines[l - 1];
                    // only the arguments that say nothing themselves : a number , true , a constructor of numbers
                    const char ch = col - 1 < text.size() ? text[col - 1] : 0;
                    const bool literal = isdigit((unsigned char)ch) || ch == '-' || text.compare(col - 1 , 4 , "true") == 0 || text.compare(col - 1 , 5 , "false") == 0;
                    if(!literal) continue;
                    r += (r.empty() ? "{" : ",{") + ("\"line\":" + std::to_string(f.map[l - 1].second)) + ",\"col\":" + std::to_string(col - 1) + ",\"name\":" + json(names[i]) + "}";
                }
            }
        }
        hints(f , x.p , first , last , r);
    }
}

static std::string cmdHints(const Request& q , const uint32_t last)
{
    const Located at = locate(q);
    if(!at.unit) return "[]";
    const int end = at.flat->find(q.file , last);
    if(end < at.line) return "[]";
    Com<IDxcCursor> c;
    at.unit->tu->GetCursor(c.out());
    std::string r;
    if(c) hints(*at.flat , c.p , at.line + 1 , end + 1 , r);
    return "[" + r + "]";
}

// what every name of a file is : [line , col , size , kind of the cursor , 1 : global + 2 : const] , 501 : a macro
static std::string cmdTokens(const std::string& root , const std::string& file)
{
    const auto flat = flatten(root , true);
    Unit* u = flat ? unitOf(root , flat) : nullptr;
    if(!u) return "[]";
    const std::string key = keyOf(file);
    uint32_t id = 0;
    while(id < flat->keys.size() && flat->keys[id] != key) id++;
    if(id == flat->keys.size()) return "[]";

    std::unordered_set<std::string> macros;
    for(const std::string& l : flat->lines)
    {
        const size_t h = l.find_first_not_of(" \t");
        if(h == std::string::npos || l[h] != '#') continue;
        const size_t d = l.find_first_not_of("# \t" , h);
        if(d == std::string::npos || l.compare(d , 6 , "define") != 0) continue;
        const size_t a = l.find_first_not_of(" \t" , d + 6);
        size_t b = a;
        while(a != std::string::npos && b < l.size() && isId(l[b])) b++;
        if(a != std::string::npos) macros.insert(l.substr(a , b - a));
    }

    Com<IDxcFile> f;
    u->tu->GetFile(FLAT , f.out());
    if(!f) return "[]";
    std::string r;
    bool comment = false;
    uint32_t last = 0;
    bool any = false;
    for(size_t i = 0 ; i < flat->lines.size() ; i++)
    {
        if(flat->map[i].first != id) continue;
        const uint32_t n = flat->map[i].second;
        // a header without a guard can be there twice
        if(any && n <= last) break;
        any = true;
        last = n;
        const std::string& l = flat->lines[i];
        const std::string t = trim(l);
        const bool directive = !t.empty() && t[0] == '#';
        bool str = false;
        for(size_t c = 0 ; c < l.size() ;)
        {
            if(comment){ if(l[c] == '*' && c + 1 < l.size() && l[c + 1] == '/'){ comment = false; c++; } c++; continue; }
            if(str){ if(l[c] == '\\') c++; else if(l[c] == '"') str = false; c++; continue; }
            if(l[c] == '"'){ str = true; c++; continue; }
            if(l[c] == '/' && c + 1 < l.size() && l[c + 1] == '/') break;
            if(l[c] == '/' && c + 1 < l.size() && l[c + 1] == '*'){ comment = true; c += 2; continue; }
            if(!isId(l[c])){ c++; continue; }
            size_t e = c;
            while(e < l.size() && isId(l[e])) e++;
            const std::string w = l.substr(c , e - c);
            const size_t at = c;
            c = e;
            if(isdigit((unsigned char)w[0])) continue;
            int kind = 0 , mods = 0;
            if(macros.contains(w)) kind = 501;
            else if(!directive)
            {
                Com<IDxcSourceLocation> p;
                Com<IDxcCursor> x , ref;
                u->tu->GetLocation(f.p , (unsigned)i + 1 , (unsigned)at + 1 , p.out());
                if(p) u->tu->GetCursorForLocation(p.p , x.out());
                if(!x) continue;
                IDxcCursor* y = x.p;
                x->GetReferencedCursor(ref.out());
                if(ref){ BOOL null = FALSE; ref->IsNull(&null); if(!null) y = ref.p; }
                if(nameOf(y) != w) continue;
                kind = (int)kindOf(y);
                if(kind == DxcCursor_VarDecl)
                {
                    Com<IDxcCursor> parent;
                    y->GetSemanticParent(parent.out());
                    const int pk = parent ? (int)kindOf(parent.p) : 0;
                    if(pk == DxcCursor_TranslationUnit || pk == DxcCursor_Namespace) mods |= 1;
                }
                if((kind == DxcCursor_VarDecl || kind == DxcCursor_ParmDecl) && typeOf(y).rfind("const " , 0) == 0) mods |= 2;
            }
            if(kind) r += (r.empty() ? "[" : ",[") + std::to_string(n) + "," + std::to_string(at) + "," + std::to_string(w.size()) + "," + std::to_string(kind) + "," + std::to_string(mods) + "]";
        }
    }
    return "[" + r + "]";
}

// the functions with this name as they are written in the sources : with out and inout , also from the files that are not included
static std::string cmdDeclared(const std::string& root , const std::string& name)
{
    std::string r;
    std::set<std::string> done;
    const auto scan = [&](const Source& s , const bool included)
    {
        const auto& lines = *s.lines;
        bool comment = false;
        for(size_t i = 0 ; i < lines.size() ; i++)
        {
            const std::string& l = lines[i];
            const bool in = comment;
            comment = commentAfter(l , comment);
            if(in) continue;
            const size_t slash = l.find("//");
            for(size_t a = l.find(name); a != std::string::npos && a < slash; a = l.find(name , a + 1))
            {
                const size_t e = a + name.size();
                if((a > 0 && isId(l[a - 1])) || (e < l.size() && isId(l[e]))) continue;
                const size_t open = l.find_first_not_of(" \t" , e);
                if(open == std::string::npos || l[open] != '(') continue;
                // a type before the name : not a call , not a statement
                std::string type = trim(l.substr(0 , a));
                if(type.empty() || type.find_first_of("=(){};.,?!+-/") != std::string::npos || type.ends_with(":") || type.ends_with("*")) continue;
                size_t w = type.size();
                while(w > 0 && isId(type[w - 1])) w--;
                const std::string lastWord = type.substr(w);
                if(lastWord == "return" || lastWord == "else" || lastWord == "case" || type[0] == '#') continue;
                for(const char* q : {"static " , "inline " , "export "}) while(type.rfind(q , 0) == 0) type = trim(type.substr(strlen(q)));
                if(type.rfind("template" , 0) == 0) if(const size_t g = type.rfind('>'); g != std::string::npos && g + 1 < type.size()) type = trim(type.substr(g + 1));

                std::string text;
                int depth = 0;
                bool ends = false;
                for(size_t k = i ; k < lines.size() && k < i + 40 && !ends ; k++)
                {
                    const std::string& m = lines[k];
                    for(size_t c = k == i ? open : 0 ; c < m.size() ; c++)
                    {
                        if(m[c] == '/' && c + 1 < m.size() && m[c + 1] == '/') break;
                        const char ch = m[c];
                        if(ch == '(') depth++;
                        if(isspace((unsigned char)ch)){ if(!text.empty() && text.back() != ' ' && text.back() != '(') text += ' '; }
                        else
                        {
                            if((ch == ',' || ch == ')') && !text.empty() && text.back() == ' ') text.pop_back();
                            text += ch;
                            if(ch == ',') text += ' ';
                        }
                        if(ch == ')' && --depth == 0){ ends = true; break; }
                    }
                    if(!text.empty() && text.back() != ' ' && text.back() != '(') text += ' ';
                }
                if(!ends) continue;
                text = trim(text);
                if(!done.insert(text).second) continue;
                r += (r.empty() ? "{" : ",{") + ("\"type\":" + json(type)) + ",\"sig\":" + json(name + text) + ",\"file\":" + json(s.path) + ",\"line\":" + std::to_string(i) + ",\"included\":" + (included ? "true" : "false") + "}";
            }
        }
    };
    std::unordered_set<std::string> inside;
    if(const auto flat = flatten(root , false))
        for(const auto& p : flat->files){ inside.insert(keyOf(p)); if(const auto s = load(p)) scan(*s , true); }
    if(r.empty()) for(const auto& p : projectFiles()) if(!inside.contains(keyOf(p))) if(const auto s = load(p)) scan(*s , false);
    return "[" + r + "]";
}

static std::string cmdCompile(const std::string& root , const std::vector<std::string>& args)
{
    const auto flat = flatten(root , false);
    if(!flat) return "null";
    std::string diags;

    std::vector<std::wstring> w{wide(FLAT)};
    // [numthreads] without [shader("compute")] is no entry of a library : the file is compiled as a compute shader
    std::string main;
    if(const auto s = load(root); s && s->entry && !s->stage)
    {
        bool after = false;
        for(const std::string& l : *s->lines)
        {
            if(l.find("[numthreads") != std::string::npos) after = true;
            const size_t v = after ? l.find("void ") : std::string::npos;
            if(v == std::string::npos) continue;
            size_t a = l.find_first_not_of(" \t" , v + 5) , b = a;
            while(b < l.size() && isId(l[b])) b++;
            if(a != std::string::npos) main = l.substr(a , b - a);
            break;
        }
    }
    for(size_t i = 0 ; i < args.size() ; i++)
    {
        const bool profile = !main.empty() && i > 0 && args[i - 1] == "-T" && args[i].rfind("lib" , 0) == 0;
        w.push_back(wide(profile ? "cs" + args[i].substr(3) : args[i]));
    }
    if(!main.empty()){ w.push_back(L"-E"); w.push_back(wide(main)); }
    std::vector<LPCWSTR> p;
    for(const auto& a : w) p.push_back(a.c_str());

    DxcBuffer b{};
    b.Ptr = flat->text.data();
    b.Size = flat->text.size();
    b.Encoding = DXC_CP_UTF8;
    Com<IDxcResult> res;
    const HRESULT hr = g_compiler->Compile(&b , p.data() , (UINT32)p.size() , nullptr , IID_Result , (void**)res.out());
    HRESULT status = E_FAIL;
    std::string log;
    if(SUCCEEDED(hr) && res)
    {
        res->GetStatus(&status);
        Com<IDxcBlobUtf8> e;
        Com<IDxcBlobWide> n;
        res->GetOutput(DXC_OUT_ERRORS , IID_BlobUtf8 , (void**)e.out() , nullptr);
        if(e && e->GetStringLength()) log.assign(e->GetStringPointer() , e->GetStringLength());
    }
    else log = "dxc could not start : check the flags ( mox-hlsl.flags )";

    std::stringstream in(log);
    const std::string prefix = std::string(FLAT) + ":";
    std::string loose;
    for(std::string l; std::getline(in , l);)
    {
        if(!l.empty() && l.back() == '\r') l.pop_back();
        int line = 0 , col = 0;
        size_t m = std::string::npos;
        if(l.rfind(prefix , 0) == 0)
        {
            int used = 0;
            if(sscanf(l.c_str() + prefix.size() , "%d:%d:%n" , &line , &col , &used) == 2) m = prefix.size() + used;
        }
        const size_t from = m == std::string::npos ? 0 : m;
        int severity = -1;
        size_t skip = 0;
        for(const auto& [word , s] : {std::pair<const char* , int>{"fatal error: " , 4} , {"error: " , 3} , {"warning: " , 2} , {"note: " , 1}})
        {
            const size_t f = l.find_first_not_of(' ' , from);
            if(f != std::string::npos && l.compare(f , strlen(word) , word) == 0){ severity = s; skip = f + strlen(word); break; }
        }
        if(severity < 0){ if(m == std::string::npos && l.find("dxc") != std::string::npos) loose += l + "\n"; continue; }
        std::string at = line > 0 ? mapped(*flat , line , col) : std::string{};
        if(at.empty()) at = "\"file\":" + json(flat->files.back()) + ",\"line\":0,\"col\":0";
        if(line <= 0) at = "\"file\":" + json(load(root)->path) + ",\"line\":0,\"col\":0";
        diags += (diags.empty() ? "{" : ",{") + at + ",\"severity\":" + std::to_string(severity) + ",\"message\":" + json(l.substr(skip)) + "}";
    }
    if(FAILED(status) && diags.empty()) diags = "{\"file\":" + json(load(root)->path) + ",\"line\":0,\"col\":0,\"severity\":3,\"message\":" + json(loose.empty() ? (log.empty() ? "dxc failed without a message" : log) : loose) + "}";
    return "{\"ok\":" + std::string(SUCCEEDED(status) ? "true" : "false") + ",\"diags\":[" + diags + "],\"files\":" + filesJson(*flat) + "}";
}

static std::string cmdPreprocessed(const std::string& root)
{
    const auto flat = flatten(root , false);
    return flat ? json(flat->text) : "null";
}

// is a flag known to this dxcompiler : a tiny shader is compiled with it
static bool knows(const std::string& flag)
{
    const std::string text = "[shader(\"compute\")][numthreads(1 , 1 , 1)] void main(){}";
    std::vector<std::wstring> w{L"flag.hlsl" , L"-spirv" , L"-T" , L"lib_6_7" , L"-fspv-target-env=vulkan1.3" , wide(flag)};
    std::vector<LPCWSTR> p;
    for(const auto& a : w) p.push_back(a.c_str());
    DxcBuffer b{text.data() , text.size() , DXC_CP_UTF8};
    Com<IDxcResult> res;
    if(FAILED(g_compiler->Compile(&b , p.data() , (UINT32)p.size() , nullptr , IID_Result , (void**)res.out())) || !res) return false;
    HRESULT s = E_FAIL;
    res->GetStatus(&s);
    return SUCCEEDED(s);
}

// ---------------------------------------------------------------------------------------------------------------- the loop

static bool readLine(std::string& l)
{
    l.clear();
    for(int c; (c = fgetc(stdin)) != EOF;){ if(c == '\n') return true; l += (char)c; }
    return false;
}

static void answer(const std::string& id , const std::string& result)
{
    const std::string s = "{\"id\":" + id + ",\"result\":" + result + "}\n";
    fwrite(s.data() , 1 , s.size() , stdout);
    fflush(stdout);
}

int main(int argc , char** argv)
{
    _setmode(_fileno(stdin) , _O_BINARY);
    _setmode(_fileno(stdout) , _O_BINARY);
    if(argc < 2) return 1;

    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW() , &wargc);
    const HMODULE dll = LoadLibraryExW(wargv[1] , nullptr , LOAD_WITH_ALTERED_SEARCH_PATH);
    if(!dll){ fprintf(stderr , "can not load dxcompiler.dll , error %lu\n" , GetLastError()); return 2; }
    const auto create = (DxcCreateInstanceProc)(void*)GetProcAddress(dll , "DxcCreateInstance");
    if(!create || FAILED(create(CLSID_DxcIntelliSense , IID_Sense , (void**)g_sense.out())) || FAILED(create(CLSID_DxcCompiler , IID_Compiler3 , (void**)g_compiler.out())))
    {
        fprintf(stderr , "this dxcompiler.dll has no IntelliSense or no IDxcCompiler3\n");
        return 3;
    }
    g_sense->CreateIndex(g_index.out());

    for(std::string head; readLine(head);)
    {
        std::stringstream h(head);
        std::string id , cmd;
        int n = 0;
        h >> id >> cmd >> n;
        std::vector<std::string> f(n);
        for(auto& x : f)
        {
            std::string size;
            if(!readLine(size)) return 0;
            x.resize(std::stoull(size));
            if(!x.empty() && fread(x.data() , 1 , x.size() , stdin) != x.size()) return 0;
        }
        f.resize(std::max<size_t>(f.size() , 6));

        const auto request = [&]{ return Request{f[0] , f[1] , (uint32_t)atoi(f[2].c_str()) , (uint32_t)atoi(f[3].c_str())}; };

        if(cmd == "config")
        {
            g_includeDirs = splitLines(f[0]);
            g_senseArgs = splitLines(f[1]);
            g_standaloneHeader = f[2];
            g_project = f[3];
            g_units.clear();
            answer(id , "true");
        }
        else if(cmd == "overlay"){ g_overlay[keyOf(f[0])] = makeSource(f[0] , f[1]); answer(id , "true"); }
        else if(cmd == "close"){ g_overlay.erase(keyOf(f[0])); answer(id , "true"); }
        else if(cmd == "live") answer(id , cmdLive(f[0]));
        else if(cmd == "compile") answer(id , cmdCompile(f[0] , splitLines(f[1])));
        else if(cmd == "flat") answer(id , cmdPreprocessed(f[0]));
        else if(cmd == "knows") answer(id , knows(f[0]) ? "true" : "false");
        else if(cmd == "complete")
        {
            std::string type;
            const auto items = completeAt(request() , &type);
            answer(id , "{\"items\":" + itemsJson(items) + ",\"type\":" + json(type) + "}");
        }
        else if(cmd == "signatures")
        {
            // the overloads : everything with this name that can stand at this place
            std::vector<Item> r;
            for(auto& i : completeAt(request())) if(i.name == f[4] && i.signature.find('(') != std::string::npos) r.push_back(i);
            answer(id , itemsJson(r));
        }
        else if(cmd == "cursor") answer(id , cmdCursor(request()));
        else if(cmd == "references") answer(id , cmdReferences(request()));
        else if(cmd == "symbols") answer(id , cmdSymbols(f[0] , f[1]));
        else if(cmd == "declared") answer(id , cmdDeclared(f[0] , f[1]));
        else if(cmd == "tokens") answer(id , cmdTokens(f[0] , f[1]));
        else if(cmd == "hints") answer(id , cmdHints(request() , (uint32_t)atoi(f[3].c_str())));
        else if(cmd == "entry"){ const auto s = load(f[0]); answer(id , !s ? "null" : s->entry ? "true" : "false"); }
        else if(cmd == "resolve")
        {
            const std::string p = resolve(f[0] , f[1]);
            answer(id , p.empty() ? "null" : json(realPath(p)));
        }
        else if(cmd == "files")
        {
            std::string r;
            for(const auto& p : projectFiles()) r += (r.empty() ? "" : ",") + json(p);
            answer(id , "[" + r + "]");
        }
        else if(cmd == "includers")
        {
            std::string r;
            for(const auto& p : includers(f[0] , splitLines(f[1]))) r += (r.empty() ? "" : ",") + json(p);
            answer(id , "[" + r + "]");
        }
        else answer(id , "null");
    }
    // the order of the statics and of the unloading of the dll does not matter then
    fflush(stdout);
    ExitProcess(0);
}
