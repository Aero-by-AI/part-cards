# Part of live-weights (5d0d551), cut to what this tool uses. https://github.com/Aero-by-AI/live-weights
import bisect
import glob
import json
import os
import re
import struct
import subprocess
import threading
import time

import numpy as np


# ===== live_weights =====
TIPOS = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1',
         10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS',
         17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S',
         23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64', 29: 'IQ1_M', 30: 'BF16'}
# types this program can read as numbers and write back: (elements per block, bytes per block)
EDITAVEIS = {'F32': (1, 4), 'F16': (1, 2), 'BF16': (1, 2), 'Q8_0': (32, 34)}
ESTADO = '/var/tmp/pesos_vivo'


def fim(msg):
    print(msg)
    e = SystemExit(1)
    e.msg = msg
    raise e


def achar_processo(pid=None):
    if pid is None:
        r = subprocess.run(['pgrep', '-f', r'(gufo serve|llama-server).* --model |llama-server.* -m '],
                           capture_output=True, text=True)
        cands, na_cpu = [], []
        for p in r.stdout.split():
            try:
                arq = sum(1 for l in open(f'/proc/{p}/maps') if '/dev/dri/' in l)
                gguf = len(mapas_arquivo(p))
            except OSError:
                continue
            if arq:
                cands.append((arq, int(p)))
            elif gguf:
                na_cpu.append((gguf, int(p)))
        if not cands and len(na_cpu) > 1:
            fim('More than one CPU-only engine is running (pids ' + ', '.join(str(p) for _, p in sorted(na_cpu, key=lambda c: c[1]))
                + '). Pass --pid to choose one.')
        if not cands and not na_cpu:
            fim('No engine with a model on the GPU, or with the GGUF mapped on the CPU, was found. Pass --pid.')
        pid = max(cands or na_cpu)[1]                  # the GPU takes precedence; without one, the only engine on the CPU
    args = open(f'/proc/{pid}/cmdline', 'rb').read().decode('utf-8', 'replace').split('\0')
    modelo = None
    for i, a in enumerate(args):
        if a in ('--model', '-m') and i + 1 < len(args):
            modelo = args[i + 1]
            break
    if not modelo:
        fim(f'Process {pid} has no --model on its command line.')
    inicio = open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()[19]
    return pid, modelo, inicio


def arquivos_do_modelo(pid, modelo):
    """Paths as seen from outside the container (through /proc/<pid>/root)."""
    raiz = f'/proc/{pid}/root' if modelo.startswith('/') else f'/proc/{pid}/cwd/'
    m = re.match(r'(.*)-\d{5}-of-(\d{5})\.gguf$', modelo)
    if m:
        return sorted(glob.glob(f'{raiz}{m.group(1)}-*-of-{m.group(2)}.gguf'))
    return [raiz + modelo]


def ler_gguf(caminho):
    f = open(caminho, 'rb')
    tam = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def u32():
        return struct.unpack('<I', f.read(4))[0]

    def u64():
        return struct.unpack('<Q', f.read(8))[0]

    def texto():
        return f.read(u64()).decode('utf-8', 'replace')

    def valor(t):
        if t == 8:
            return texto()
        if t == 9:
            it, n = u32(), u64()
            if it in tam:
                f.seek(tam[it] * n, 1)
                return None
            return [valor(it) for _ in range(n)]
        return f.read(tam[t])

    if f.read(4) != b'GGUF':
        fim(f'{caminho} is not a GGUF')
    u32()
    nt, nk, alin = u64(), u64(), 32
    for _ in range(nk):
        k, t = texto(), u32()
        v = valor(t)
        if k == 'general.alignment':
            alin = struct.unpack('<I', v)[0]
    ts = []
    for _ in range(nt):
        nome, nd = texto(), u32()
        dims = [u64() for _ in range(nd)]
        ts.append((nome, dims, u32(), u64()))
    base = (f.tell() + alin - 1) // alin * alin
    saida = {}
    for nome, dims, tipo, off in ts:
        tn = TIPOS.get(tipo, str(tipo))
        n = int(np.prod(dims)) if dims else 1
        if tn in EDITAVEIS:
            e, b = EDITAVEIS[tn]
            nbytes = n // e * b
        else:
            nbytes = None  # size comes from the distance to the next tensor
        saida[nome] = {'dims': dims, 'tipo': tn, 'arq': caminho, 'pos': base + off, 'bytes': nbytes, 'n': n}
    ordem = sorted(saida.values(), key=lambda t: t['pos'])
    total = os.path.getsize(caminho)
    for i, t in enumerate(ordem):
        if t['bytes'] is None:
            t['bytes'] = (ordem[i + 1]['pos'] if i + 1 < len(ordem) else total) - t['pos']
    return saida


def ate_a_pagina(end, falta):
    """How much fits in one request: up to the next 4 KB boundary, and from there on pieces that start on it.
    amdgpu copies 4 KB at a time straight from the address asked for, without checking whether the block of video memory ends halfway: what goes past the end lands in the neighboring tensor."""
    return min(falta, -end % 4096 or 64 << 20)


class Memoria:
    proibido = ()   # ranges that are the GGUF file mapped shared: writing there could change the file

    def __init__(self, pid, escrever=False):
        self.fd = os.open(f'/proc/{pid}/mem', os.O_RDWR if escrever else os.O_RDONLY)

    def ler(self, end, n):
        partes, lido = [], 0
        while lido < n:
            b = os.pread(self.fd, ate_a_pagina(end + lido, n - lido), end + lido)
            if not b:
                raise OSError(f'short read at {end + lido:#x}')
            partes.append(b)
            lido += len(b)
        return b''.join(partes)

    ao_gravar = None   # hook(end, n) called before each write (undo history)

    def gravar(self, end, dados):
        for a, b in self.proibido:
            if a <= end < b:
                fim('This llama.cpp uses the GGUF file straight from memory (mmap), read-only. Use "Make editable" before editing.')
        if self.ao_gravar:
            self.ao_gravar(end, len(dados))
        feito = 0
        dados = memoryview(dados)
        while feito < len(dados):
            feito += os.pwrite(self.fd, dados[feito:feito + ate_a_pagina(end + feito, len(dados) - feito)], end + feito)


def mapas_gpu(pid):
    saida = []
    for l in open(f'/proc/{pid}/maps'):
        p = l.split()
        if len(p) >= 6 and p[1].startswith('rw') and '/dev/dri/' in p[5]:
            a, b = (int(x, 16) for x in p[0].split('-'))
            saida.append((a, b))
    return saida


def amostra_disco(t, pos, n):
    with open(t['arq'], 'rb') as f:
        f.seek(t['pos'] + pos)
        return f.read(n)


def confere(mem, t, end):
    """Compares the start, middle and end of the tensor in memory against the disk."""
    for pos in (0, t['bytes'] // 2, max(0, t['bytes'] - 4096)):
        n = min(4096, t['bytes'] - pos)
        if mem.ler(end + pos, n) != amostra_disco(t, pos, n):
            return False
    return True


def mapas_arquivo(pid):
    """Mappings of the GGUF file itself in the process (llama.cpp on CPU): (start, end, permissions, offset, path)."""
    saida = []
    for l in open(f'/proc/{pid}/maps'):
        p = l.rstrip('\n').split(None, 5)
        if len(p) == 6 and p[5].endswith('.gguf'):
            a, b = (int(x, 16) for x in p[0].split('-'))
            saida.append((a, b, p[1], int(p[2], 16), p[5]))
    return saida


def localizar_arquivo(pid, tensores):
    achados = {}
    for a, b, perm, desl, caminho in mapas_arquivo(pid):
        base = os.path.basename(caminho)
        for nome, t in tensores.items():
            if os.path.basename(t['arq']) == base and desl <= t['pos'] and t['pos'] + t['bytes'] <= desl + (b - a):
                achados[nome] = a + t['pos'] - desl
    return achados


def localizar_dentro(pid, mem, tensores, ja):
    """llama.cpp packs several tensors into the same GPU block: search for each one by its start, inside the blocks."""
    cab, grupos = {}, {}
    for n, t in tensores.items():
        if n not in ja and t['bytes'] >= 16:
            cab[n] = amostra_disco(t, 0, min(4096, t['bytes']))
            grupos.setdefault((cab[n], t['bytes']), []).append(n)
    chaves = {}
    for g in grupos.values():
        if len(g) == 1 and cab[g[0]][:8] != b'\0' * 8:      # repeated content: no way to tell which is which
            chaves.setdefault(int.from_bytes(cab[g[0]][:8], 'little'), []).append(g[0])
    if not chaves:
        return {}
    arr = np.array(sorted(chaves), dtype=np.uint64)
    achados = {}
    for a, b in mapas_gpu(pid):
        for p in range(a, b, 64 << 20):
            try:
                d = mem.ler(p, min(64 << 20, b - p))
            except OSError:
                break
            v = np.frombuffer(d, '<u8', len(d) // 8)
            for j in np.flatnonzero(np.isin(v, arr)):
                end = p + int(j) * 8
                for n in chaves[int(v[j])]:
                    t = tensores[n]
                    if n in achados or end + t['bytes'] > b:
                        continue
                    try:
                        if mem.ler(end, len(cab[n])) == cab[n] and confere(mem, t, end):
                            achados[n] = end
                    except OSError:
                        pass
    return achados


def _args(pid):
    return open(f'/proc/{pid}/cmdline', 'rb').read().decode('utf-8', 'replace').split('\0')


def info_motor(pid):
    args = _args(pid)
    motor = 'gufo' if any('gufo' in a for a in args[:4]) else 'llama'
    porta = 8091 if motor == 'gufo' else 8080
    for i, a in enumerate(args):
        if a == '--port' and i + 1 < len(args) and args[i + 1].isdigit():
            porta = int(args[i + 1])
    return motor, porta


def config_motor():
    """URL, model id and key of the engine: the same for the panel, the command line and the startup diagnosis.
    LIVE_WEIGHTS_URL is only needed when the process port is not the one reachable from here (container, another machine)."""
    return {'url': (os.environ.get('LIVE_WEIGHTS_URL') or '').rstrip('/') or None,
            'modelo': os.environ.get('LIVE_WEIGHTS_MODEL') or None,
            'chave': os.environ.get('LIVE_WEIGHTS_API_KEY') or None}


def url_motor(porta):
    return config_motor()['url'] or f'http://127.0.0.1:{porta}'


def cabecalhos():
    c = {'Content-Type': 'application/json'}
    if config_motor()['chave']:
        c['Authorization'] = 'Bearer ' + config_motor()['chave']
    return c


def _abre(url, espera):
    import urllib.request
    return urllib.request.urlopen(urllib.request.Request(url, headers=cabecalhos()), timeout=espera)


def saude(url, espera=2):
    """'pronto' (200, ready), 'carregando' (503 while the model loads), 'sem chave' (401/403: up, but it refused the key),
    'erro' (any other error response, such as 500) or 'fora' (unreachable: nobody answered).
    /health tells readiness; for an engine without that route (404), /v1/models is used."""
    import urllib.error
    for rota in ('/health', '/v1/models'):
        try:
            _abre(url + rota, espera).close()
            return 'pronto'
        except urllib.error.HTTPError as e:
            if e.code == 404 and rota == '/health':
                continue
            return 'carregando' if e.code == 503 else 'sem chave' if e.code in (401, 403) else 'erro'
        except Exception:
            return 'fora'
    return 'fora'


def motor_pronto(pid, porta, inicio):
    """Has the engine finished loading? It answers on its port; or the process is more than 15 min old (port out of reach)."""
    estado = saude(url_motor(porta))
    if estado != 'fora':
        return estado in ('pronto', 'sem chave')         # refusing the key means the engine is up; a server error (500) does not
    try:
        idade = float(open('/proc/uptime').read().split()[0]) - int(inicio) / os.sysconf('SC_CLK_TCK')
    except (OSError, ValueError):
        return True
    return idade > 900


def localizar(pid, mem, tensores):
    mapas = mapas_gpu(pid)
    inicio = {}
    for a, b in mapas:
        try:
            inicio.setdefault(mem.ler(a, 32), []).append((a, b))
        except OSError:
            pass
    achados, usados = {}, set()
    for nome, t in tensores.items():
        cab = amostra_disco(t, 0, min(32, t['bytes']))
        for a, b in inicio.get(cab, []) if len(cab) == 32 else []:
            if a not in usados and b - a >= t['bytes'] and confere(mem, t, a):
                achados[nome] = a
                usados.add(a)
                break
    return achados


def bate(mem, t, end):
    """Is the tensor really at this address? Compares with the file; memory that already left the process counts as no."""
    try:
        mem.ler(end, 1)
        mem.ler(end + t['bytes'] - 1, 1)
    except OSError:
        return False
    return confere(mem, t, end)


def localizar_colados(mem, tensores, ende):
    """gufo keeps attn_q, attn_k and attn_v in a single block, one after the other and with the bytes unchanged: the address comes from attn_q."""
    achados = {}
    for q, end in ende.items():
        if not q.endswith('.attn_q.weight'):
            continue
        end += tensores[q]['bytes']
        for letra in 'kv':
            n = q[:-len('q.weight')] + letra + '.weight'
            if n in ende or n not in tensores or not bate(mem, tensores[n], end):
                break
            achados[n] = end
            end += tensores[n]['bytes']
    return achados


def conferir_enderecos(mem, tensores, est):
    """Once per model load, with the model already loaded: drops the addresses that no longer hold the tensor and adds the adjacent ones.
    gufo uploads some tensors (ffn_gate_inp) only to convert them and then frees the memory; writing there would corrupt something else.
    A tensor that was edited or pulled in Partial load differs from the file on purpose and stays as it is."""
    puxadas = est.get('carga') or {}
    fora = [n for n, e in est['ende'].items()
            if n not in est['editados'] and not puxadas.get(n) and not bate(mem, tensores[n], e)]
    for n in fora:
        del est['ende'][n]
    novos = localizar_colados(mem, tensores, est['ende'])
    est['ende'].update(novos)
    est['colados'], est['conferido'] = sorted(novos), True
    return fora, novos


FICHA_CAMPOS = """hc_attn_norm hc_attn_down hc_attn_up hc_attn_inject hc_ffn_norm hc_ffn_down hc_ffn_up hc_ffn_inject
ssm_qkv ssm_gate ssm_conv1d ssm_dt.bias ssm_a ssm_norm ssm_out ssm_in ssm_alpha_beta attn_q attn_k attn_v attn_output attn_q_norm attn_k_norm
indexer.q_proj indexer.k_proj indexer.q_norm indexer.k_norm attn_qkv ple_key ple_value ple_norm_key ple_norm_query ple_norm_conv ple_conv1d
router ffn_gate_exps ffn_up_exps ffn_down_exps""".split()
FICHA, FICHA_CAB, CAMADA = 40, 32, 1992
FICHA_TIPO = {'F32': 0, 'F16': 1, 'Q8_0': 8, 'BF16': 30}


def ram_do_motor(pid):
    """Ranges of the process's own RAM already in use, the heap first. Pages it never touched are left out."""
    regioes = []
    for l in open(f'/proc/{pid}/maps'):
        p = l.split(None, 5)
        nome = p[5].strip() if len(p) > 5 else ''
        if p[1].startswith('rw') and nome in ('[heap]', ''):
            a, b = (int(x, 16) for x in p[0].split('-'))
            regioes.append((nome == '', a, b))
    pag = os.sysconf('SC_PAGE_SIZE')
    with open(f'/proc/{pid}/pagemap', 'rb') as f:
        for _, a, b in sorted(regioes):
            f.seek(a // pag * 8)
            usada = np.frombuffer(f.read((b - a) // pag * 8), '<u8') >> 63
            corte = np.flatnonzero(np.diff(np.concatenate(([0], usada.astype(np.int8), [0]))))
            for i, j in corte.reshape(-1, 2).tolist():
                yield a + i * pag, a + j * pag


def _primeira_camada(mem, ende, ram):
    """Where the record of layer 0 starts: the ffn_down_exps addresses of three layers must appear with the right spacing between them."""
    camadas = sorted(int(n.split('.')[1]) for n in ende if n.startswith('blk.') and n.endswith('.ffn_down_exps.weight'))
    if len(camadas) < 3:
        return None
    tres = (camadas[0], camadas[1], camadas[-1])
    procura = {k: struct.pack('<Q', ende[f'blk.{k}.ffn_down_exps.weight']) for k in tres}
    desloca = FICHA_CAB + FICHA_CAMPOS.index('ffn_down_exps') * FICHA
    bases = {k: set() for k in tres}
    for a, b in ram:
        for x in range(a, b, 8 << 20):
            d = mem.ler(x, min(8 << 20, b - x))
            for k, v in procura.items():
                p = d.find(v)
                while p >= 0:
                    bases[k].add(x + p - desloca - k * CAMADA)
                    p = d.find(v, p + 1)
        certas = set.intersection(*bases.values())
        if certas:
            return certas.pop() if len(certas) == 1 else None
    return None


def localizar_fichas(mem, tensores, ende, ram, gpu):
    """The small tensors gufo copies unchanged (norms, ssm_a, ssm_dt.bias, ssm_conv1d, indexer.k_proj): the address comes from the record
    the engine itself uses. Only tensors identical to the whole file are added. If the record disagrees with an already known address, nothing is added."""
    base = _primeira_camada(mem, ende, ram)
    if base is None:
        return {}
    achados, tomado = {}, sorted((e, e + tensores[n]['bytes']) for n, e in ende.items())
    for k in range(1 + max(int(n.split('.')[1]) for n in tensores if n.startswith('blk.'))):
        try:
            d = mem.ler(base + k * CAMADA + FICHA_CAB, FICHA * len(FICHA_CAMPOS))
        except OSError:
            break
        for i, campo in enumerate(FICHA_CAMPOS):
            nome = f'blk.{k}.{campo}' + ('' if campo in ('ssm_a', 'ssm_dt.bias') else '.weight')
            end, tipo = struct.unpack_from('<QH', d, i * FICHA)
            if not end or nome not in tensores:
                continue
            t = tensores[nome]
            if nome in ende:
                if ende[nome] != end:
                    return {}
            elif tipo == FICHA_TIPO.get(t['tipo']) and any(a <= end and end + t['bytes'] <= b for a, b in gpu):
                j = bisect.bisect_left(tomado, (end,))
                livre = (j == 0 or tomado[j - 1][1] <= end) and (j == len(tomado) or end + t['bytes'] <= tomado[j][0])
                if livre and mem.ler(end, t['bytes']) == amostra_disco(t, 0, t['bytes']):
                    achados[nome] = end
                    tomado.insert(j, (end, end + t['bytes']))
    return achados


class Sessao:
    def __init__(self, pid=None, escrever=False):
        if os.geteuid() != 0:
            fim('Run with sudo.')
        self.pid, self.modelo, self.inicio = achar_processo(pid)
        self.tensores = {}
        for arq in arquivos_do_modelo(self.pid, self.modelo):
            self.tensores.update(ler_gguf(arq))
        self.mem = Memoria(self.pid, escrever)
        self.motor, self.porta = info_motor(self.pid)
        self.mem.proibido = [(m[0], m[1]) for m in mapas_arquivo(self.pid) if 's' in m[2]]
        os.makedirs(ESTADO, exist_ok=True)
        self.arq_estado = f'{ESTADO}/{self.pid}.json'
        est = {}
        if os.path.exists(self.arq_estado):
            est = json.load(open(self.arq_estado))
        nova = est.get('inicio') != self.inicio or est.get('modelo') != self.modelo
        if nova or est.get('carregando'):
            pronto = motor_pronto(self.pid, self.porta, self.inicio)   # before mapping
            ende = localizar(self.pid, self.mem, self.tensores)
            if self.motor == 'llama':
                ende.update(localizar_dentro(self.pid, self.mem, self.tensores, ende))
                for n, e in localizar_arquivo(self.pid, self.tensores).items():
                    ende.setdefault(n, e)
            if nova:
                # fresh model load: addresses changed and nothing is edited
                est = {'inicio': self.inicio, 'modelo': self.modelo, 'editados': {}, 'ende': ende}
            else:
                # map taken while the model was still loading: add what showed up later (addresses already found do not change)
                for n, e in ende.items():
                    est['ende'].setdefault(n, e)
            # the engine answers on its port before it finishes loading: the map only counts after two equal looks in a row
            visto = [len(est['ende']), sum(1 for l in open(f'/proc/{self.pid}/maps') if '/dev/dri/' in l)]
            ant = est.get('carregando') or {}
            iguais = ant.get('iguais', 0) + 1 if pronto and ant.get('visto') == visto else 0
            if iguais >= 2:
                est.pop('carregando', None)
            else:
                est['carregando'] = {'visto': visto, 'iguais': iguais}
            self.salvar(est)
        if not est.get('carregando') and not est.get('conferido'):
            conferir_enderecos(self.mem, self.tensores, est)
            self.salvar(est)
        if self.motor == 'gufo' and not est.get('carregando') and 'fichas' not in est:
            try:
                novos = localizar_fichas(self.mem, self.tensores, est['ende'], ram_do_motor(self.pid), mapas_gpu(self.pid))
            except OSError:                       # the engine exited or changed its memory midway: go without them, the rest of the map is valid
                novos = {}
            est['ende'].update(novos)
            est['fichas'] = sorted(novos)
            self.salvar(est)
        self.est = est
        self.ende = est['ende']

    def salvar(self, est=None):
        e = est or self.est
        # a tensor edited in this load stays listed after it is restored: this is the list the restore check compares
        e.setdefault('tocados_desde', time.strftime('%d/%m %H:%M:%S'))
        tocados = e.setdefault('tocados', {})
        for n in e.get('editados', {}):
            tocados.setdefault(n, time.strftime('%d/%m %H:%M:%S'))
        json.dump(e, open(self.arq_estado, 'w'))

    def tensor(self, nome):
        if nome not in self.tensores:
            perto = [n for n in self.tensores if nome in n][:8]
            fim(f'Tensor "{nome}" does not exist.' + (' Similar: ' + ', '.join(perto) if perto else ''))
        if nome not in self.ende:
            fim(f'"{nome}" was not found: it lives on the CPU or is a small tensor stored together with others (not mapped yet).')
        return self.tensores[nome], self.ende[nome]

    def marcar(self, nome, texto):
        self.est['editados'].setdefault(nome, []).append(time.strftime('%d/%m %H:%M:%S ') + texto)
        self.salvar()


# ===== trabalho =====
_T = threading.Lock()                        # guards DONO for an instant; never held during a job
DONO = None                                  # ticket of whoever holds the reservation


def _frase(f):
    return f"The weights are in use by {f['quem']}" + (f" ({f['oque']})" if f['oque'] else '') + f" since {f['hora']}."


def nascimento(pid):
    """When the process was born (changes if the number is reused), or None if it no longer exists."""
    try:
        with open(f'/proc/{int(pid)}/stat') as f:
            return f.read().rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError, ValueError, TypeError):
        return None


def _da_vez():
    """The ticket that counts now. The one of an outside script (pid) dies with it: it never gets stuck."""
    f = DONO
    return None if f and f['pid'] and nascimento(f['pid']) != f['nasceu'] else f


def _tenta(quem, oque, passa, visita, pid):
    """(new ticket, None) or (None, ticket of whoever is ahead)."""
    global DONO
    with _T:
        f = _da_vez()
        nova = {'quem': quem, 'oque': oque, 'hora': time.strftime('%H:%M'), 'desde': time.time(), 'passa': passa, 'visita': None,
                'pid': pid, 'nasceu': nascimento(pid) if pid else None}
        if f is None:
            DONO = nova
        elif visita and quem in f['passa'] and f['visita'] is None:
            f['visita'] = nova
        else:
            return None, (f['visita'] or f) if visita and quem in f['passa'] else f
        return nova, None


def pegar(quem, oque='', passa=(), visita=False, pid=None):
    """Returns the reservation ticket, or refuses right away.
    passa   who may work while this ticket holds the reservation: 'Editor' (its writes) and whoever asks with visita=True.
    visita  (visit) enters the reservation of a holder that lets it through, one at a time; if the host leaves first, the visit inherits it.
    pid     outside process (script) that owns it; if it dies, the reservation is free."""
    nova, frente = _tenta(quem, oque, passa, visita, pid)
    return nova or fim(_frase(frente))


def soltar(ficha, estado=None):
    """Releases only if the ticket is still the current one. estado = job shown on screen: 'rodando' drops together with it, so nobody sees one without the other."""
    global DONO
    with _T:
        if ficha is None or DONO is None:
            return
        if DONO is ficha:
            if estado is not None:
                estado['rodando'] = False
            DONO = ficha['visita']
        elif DONO['visita'] is ficha:
            DONO['visita'] = None


def ocupado():
    """'' if the weights are free; otherwise the sentence saying who is using them."""
    f = _da_vez()
    return _frase(f) if f else ''


def _erro(e):
    return (getattr(e, 'msg', None) or str(e) or 'error') if isinstance(e, SystemExit) else f'{type(e).__name__}: {e}'


def iniciar(job, fn, quem, oque='', antes=None, no_fim=None, passo=''):
    """The only background job starter for the tabs that show `job` (rodando, passo, pct, erro, fim).
    antes   saves the request to a file: runs with the reservation already held, so a refused request leaves no trace.
    no_fim  always runs, error or not, still holding the reservation (e.g. reapplying what is on)."""
    ficha = pegar(quem, oque)

    def roda():
        try:
            try:
                fn()
                job['fim'] = time.strftime('%H:%M:%S')
            except (Exception, SystemExit) as e:
                job['erro'] = _erro(e)
            if no_fim:
                try:
                    no_fim()
                except (Exception, SystemExit) as e:
                    job['erro'] = (job['erro'] + ' | ' if job['erro'] else '') + 'while reapplying: ' + (getattr(e, 'msg', None) or str(e))
        finally:
            soltar(ficha, job)
    try:
        job.update(rodando=True, erro='', pct=0, fim='', passo=passo)
        if antes:
            antes()
        threading.Thread(target=roda, daemon=True).start()
    except BaseException:
        soltar(ficha, job)
        raise
    return {'ok': True}
