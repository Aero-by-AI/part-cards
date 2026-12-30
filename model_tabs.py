# Part of live-weights (5d0d551), cut to what this tool uses. https://github.com/Aero-by-AI/live-weights
import glob
import hashlib
import json
import os
import re
import struct
import threading
import time
import urllib.request

import live_weights as pv
import tabs
AQUI = os.path.dirname(os.path.abspath(__file__))
LISTA = {'quando': 0, 'itens': []}


def _pastas():
    """The folders with GGUF files: PESOS_MODELS, then trace/pastas.json (a list), then ~/models."""
    if os.environ.get('PESOS_MODELS'):
        return [p for p in os.environ['PESOS_MODELS'].split(os.pathsep) if p]
    try:
        return json.load(open(os.path.join(AQUI, 'trace', 'pastas.json'), encoding='utf-8'))
    except (OSError, ValueError):
        return [os.path.expanduser('~/models')]


def _modelos():
    """GGUF files in the folders listed in trace/pastas.json. Left out: image projectors, drafts, embeddings and skeleton pieces."""
    if time.time() - LISTA['quando'] > 60:
        it = {}
        for p in _pastas():
            for a in glob.glob(os.path.join(p, '**', '*.gguf'), recursive=True):
                n = os.path.basename(a)
                m = re.match(r'(.*)-(\d{5})-of-(\d{5})\.gguf$', n)
                if re.search(r'mmproj|mtp-|draft|dflash|embed|rerank|bge-|nofullattn', n, re.I) or m and m.group(2) != '00001':
                    continue
                tam = sum(os.stat(x).st_size for x in (glob.glob(glob.escape(a[:a.rindex('-00001-of-')]) + '-*.gguf') if m else [a]))
                it[a] = {'id': a, 'nome': m.group(1) if m else n[:-5], 'gb': round(tam / 1e9, 1), 'tam': tam}
        LISTA.update(quando=time.time(), itens=sorted(it.values(), key=lambda x: x['tam']))
    return LISTA['itens']


# ===== diff_repair =====
diff_repair_SRV = None


def _dr_partes(arq):
    """All the files of the model: one split into -00001-of-0000N counts as a single one."""
    m = re.match(r'(.*)-00001-of-(\d{5})\.gguf$', arq)
    return [f'{m[1]}-{k + 1:05d}-of-{m[2]}.gguf' for k in range(int(m[2]))] if m else [arq]


def _dr_marcas(arq):
    """[[real path, size, date]] of each part: if anything here changes, the comparison is no longer valid."""
    return [[os.path.realpath(p), st.st_size, st.st_mtime_ns] for p in _dr_partes(arq) for st in [os.stat(p)]]


def _dr_ids(arqs):
    """Which file it is on disk, whatever the path: the engine may see it from inside a container."""
    return {(st.st_dev, st.st_ino) for a in arqs for st in [os.stat(a)]}


def _dr_mesma(s):
    """Is the engine still the same process as in this session?"""
    return pv.nascimento(s.pid) == s.inicio


def _dr_ligado(s):
    """When the engine started. Two seconds of slack: the machine's boot clock only has whole seconds."""
    return tabs._dep_desde(s.pid)[1] + 2


def _dr_trocado(s):
    """Was any file of the loaded model replaced or modified after the engine started? Then what is in memory may not be what is on disk.
    The ctime counts too: an mv over the file brings the old date of the new file."""
    try:
        return bool(s) and any(max(st.st_mtime, st.st_ctime) > _dr_ligado(s) for a in {t['arq'] for t in list(s.tensores.values())} for st in [os.stat(a)])
    except (OSError, ValueError, IndexError):
        return False                                                             # without the file or the process, _dr_do_motor already says that neither side is the loaded one


def _dr_do_motor(s):
    """The files each tensor of the loaded model came from (empty if that cannot be known or if they changed after the model load: then neither side is the loaded one)."""
    try:
        return _dr_ids({t['arq'] for t in list(s.tensores.values())}) if s and not _dr_trocado(s) else set()
    except OSError:
        return set()


def _dr_sessao():
    """The session of this model load, for the page: like the other state routes, but without waiting for the lock. None = no engine running."""
    srv = diff_repair_SRV
    if srv.TRAVA.acquire(blocking=False):
        try:
            return srv.sessao()
        except (OSError, SystemExit, ValueError, IndexError):                    # no engine, or it exited while the panel was reading it
            return None
        finally:
            srv.TRAVA.release()
    s = srv.SES.get('s')
    return s if s and _dr_mesma(s) else None


def _dr_e_ele(motor, arqs):
    try:
        return bool(motor) and motor <= _dr_ids(arqs)
    except OSError:
        return False


def _dr_modelos(s, motor):
    ms = [dict(m) for m in _modelos()]
    if s and all(m['id'] != s.modelo for m in ms) and os.path.exists(s.modelo) and not any(_dr_e_ele(motor, _dr_partes(m['id'])) for m in ms):
        n = os.path.basename(s.modelo)
        ms.append({'id': s.modelo, 'nome': re.sub(r'-\d{5}-of-\d{5}|\.gguf', '', n), 'tam': sum(os.path.getsize(p) for p in _dr_partes(s.modelo) if os.path.exists(p))})
    nomes = [m['nome'] for m in ms]
    return [{'id': m['id'], 'tam': m['tam'], 'nome': m['nome'] if nomes.count(m['nome']) == 1 else f'{os.path.basename(os.path.dirname(m["id"]))}/{m["nome"]}',
             'carregado': _dr_e_ele(motor, _dr_partes(m['id']))} for m in ms]


# ===== part_cards =====
"""Part cards tab: what each tensor type reads, writes, stores and computes, with the effect expected from the math kept apart from the measured effect.
The cards live in part_cards/cards.json (one per type in PAPEIS, each field with the code line that supports it). The list of parts comes from the header
of the chosen GGUF. A measurement only goes in if it is from this model: the name in tensor_names/.modelo and the size and date of the measured files must match.
Viewing only reads the disk. Generating asks the loaded model (takes the reservation, does not touch the weights) and writes to part_cards/geradas.json, apart from the cards written
by hand; every generated card is a draft until someone approves it."""
part_cards_SRV = None
PC_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'part_cards')
PC_MOTORES = tuple(p for p in os.environ.get('PESOS_ENGINE_SOURCES', '').split(os.pathsep) if p)      # source folders of the engines; the ones that exist become folder suggestions
PC_JOB = {'rodando': False, 'passo': '', 'pct': 0, 'erro': '', 'fim': ''}
PC_PARA, PC_TRAVA = threading.Event(), threading.Lock()
_PC_LIDOS, _PC_GERADOR, _PC_PASTAS = {}, {}, {}


def _pc_escritor():
    """The generator (part_cards/card_writer.py), which also runs on its own from the command line. Read again if the file changes."""
    import importlib.util
    arq = os.path.join(PC_PASTA, 'card_writer.py')
    marca = os.stat(arq).st_mtime_ns
    if _PC_GERADOR.get('marca') != marca:
        e = importlib.util.spec_from_file_location('part_cards_writer', arq)
        m = importlib.util.module_from_spec(e)
        e.loader.exec_module(m)
        _PC_GERADOR.update(marca=marca, m=m)
    return _PC_GERADOR['m']


def _pc_modelo(marcas):
    """What the page needs from the model, from its parts in order. Keeps the last ones read while the files do not change."""
    k = json.dumps(marcas)
    if k not in _PC_LIDOS:
        meta, ts = {}, []
        for p, _, _ in marcas:
            m, t = _pc_escritor().cabecalho(p)
            meta, ts = {**m, **meta}, ts + t
        a = meta.get('general.architecture') or ''
        g = lambda c: int(meta.get(f'{a}.{c}') or 0)
        d, h, v = g('ssm.state_size'), g('ssm.group_count'), g('ssm.time_step_rank')
        while len(_PC_LIDOS) > 3:
            _PC_LIDOS.pop(next(iter(_PC_LIDOS)))
        _PC_LIDOS[k] = {'arquitetura': a, 'camadas': g('block_count'), 'tensores': ts,
                        'cortes': {'canais_qkv': 2 * h * d + v * d, 'canais_v': v * d, 'cabecas_v': v, 'posto_hc': g('hyper_connection.low_rank'), 'canais_hc': g('hyper_connection.count')}}
    return _PC_LIDOS[k]


def _pc_medidas(nome, marcas):
    """The zeroing tests that the Tensor names tab already ran on THIS model. Another name, or a file with another size or date: nothing."""
    try:
        with open(os.path.join(tabs.tensor_names_PASTA, '.modelo'), encoding='utf-8') as f:
            if f.read().strip() != nome:
                return []
        with open(os.path.join(tabs.tensor_names_PASTA, 'regras.json'), encoding='utf-8') as f:
            regras = json.load(f)
        pecas = tabs._tensor_names_carrega()['nomes']
        medidos, tem = {(x[1], x[2]) for x in regras['identidade']}, {(tam, data) for _, tam, data in marcas}
        if not medidos or not medidos <= tem:
            return []
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return []
    sai = []
    for tipo, x in pecas.items():
        teste, alvos = x.get('teste') or {}, (regras.get('plano') or {}).get(tipo, {}).get('alvos') or []
        lotes = {k: v['total'] for k, v in teste.items() if v.get('total')}
        erro = next((v['erro'] for v in teste.values() if v.get('erro')), None)
        if alvos and (lotes or erro):
            sai.append({'tipo': re.sub(r'\.weight$', '', tipo), 'alvos': alvos, 'veredito': x.get('efeito', ''), 'certeza': x.get('certeza', ''), 'quando': x.get('quando', ''),
                        'lotes': {k: {c: t[c] for c in ('n', 'original', 'atual', 'perdas', 'ganhos')} for k, t in lotes.items()}, 'assunto_C': (teste.get('C') or {}).get('assunto'), 'erro': erro})
    return sai


def _pc_cards():
    with open(os.path.join(PC_PASTA, 'cards.json'), encoding='utf-8') as f:
        return json.load(f)


def _pc_geradas():
    return _pc_escritor().le_geradas(os.path.join(PC_PASTA, 'geradas.json'))


def _pc_poe(chave, ficha):
    """Replaces (or removes, with None) a generated card; rereads the file under the lock, so the page and the generator do not overwrite each other."""
    with PC_TRAVA:
        g = _pc_geradas()
        g.pop(chave, None)
        if ficha:
            g[chave] = ficha
        _pc_escritor().grava_geradas(os.path.join(PC_PASTA, 'geradas.json'), g)


def _pc_pasta(arq):
    """The suggested folder for this architecture: the first one whose code mentions it. The last one is not even read, it is the fallback."""
    if arq not in _PC_PASTAS:
        ps, w = [p for p in PC_MOTORES if os.path.isdir(p)], _pc_escritor()

        def tem(p):
            try:
                return any(not aviso for _, aviso in w.Codigo(p).da_arquitetura(arq))
            except (w.SemCodigo, OSError):
                return False
        _PC_PASTAS[arq] = next((p for p in ps[:-1] if tem(p)), ps[-1] if ps else '')
    return _PC_PASTAS[arq]


def part_cards_r_fichas(_, q):
    return {**_pc_cards(), 'geradas': _pc_geradas(), 'pastas': [p for p in PC_MOTORES if os.path.isdir(p)]}


class _PcParado(Exception):
    pass


def _pc_para():
    if PC_PARA.is_set():
        raise _PcParado()


def _pc_escreve(arq, quer, pasta, lingua, cards):
    """One type at a time, each written as soon as it is ready: stopping midway keeps the ones done."""
    w = _pc_escritor()
    ouve = w.ouve_api(part_cards_SRV._api(), _pc_para)
    try:
        PC_JOB['passo'] = 'lendo o código do motor'
        cod = w.Codigo(pasta)
        for n, (tipo, dims) in enumerate(quer.items()):
            _pc_para()

            def passo(t):
                _pc_para()
                PC_JOB.update(passo=f'{tipo}: {t}', pct=int(100 * n / len(quer)))
            try:
                g = w.gera(cod, arq, tipo, dims, ouve, w.pegadas_de(cards), [c['nome'] for k, c in cards['fichas'].items() if k != tipo], lingua, passo)
            except w.SemCodigo as e:
                g = {'estado': 'sem código', 'tipo': tipo, 'arquitetura': arq, 'pasta': cod.raiz, 'quando': time.strftime('%d/%m/%Y %H:%M'), 'ficha': None, 'fontes': [], 'erros': [str(e)]}
            _pc_poe(f'{arq}|{tipo}', {**g, 'escrita_por': (ouve.modelo or [''])[0]})
    except _PcParado:
        PC_JOB['passo'] = ''
    except urllib.error.HTTPError as e:
        pv.fim(f'O modelo não aceitou o pedido (erro {e.code}).')
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        pv.fim('O modelo não respondeu. Veja se há um modelo carregado e tente de novo.')


def part_cards_r_gerar(_, q):
    s = _dr_sessao()
    m = next((m for m in _dr_modelos(s, _dr_do_motor(s)) if m['id'] == q.get('id')), None) or pv.fim('Este modelo não está no disco.')
    pasta, tipo = str(q.get('pasta') or '').strip(), q.get('tipo')
    if not pasta or not os.path.isdir(pasta):
        pv.fim('Esta pasta não existe nesta máquina.')
    M, w, cards = _pc_modelo(_dr_marcas(m['id'])), _pc_escritor(), _pc_cards()
    quer = w.faltam(cards, {} if tipo else _pc_geradas(), M['arquitetura'], M['tensores'])
    if tipo:
        if tipo not in quer:
            pv.fim('Este tipo já tem ficha conferida, ou não é deste modelo.')
        if _pc_geradas().get(f'{M["arquitetura"]}|{tipo}', {}).get('estado') == 'aprovada':
            pv.fim('Esta ficha já foi aprovada. Descarte antes de gerar outra.')
        quer = {tipo: quer[tipo]}
    if not quer:
        pv.fim('Nenhum tipo deste modelo está sem ficha.')
    if s is not None and s.est.get('editados'):
        pv.fim('Há peso editado: o modelo carregado escreveria pior. Use “Restaurar tudo” no Editor de pesos antes.')
    PC_PARA.clear()
    return pv.iniciar(PC_JOB, lambda: _pc_escreve(M['arquitetura'], quer, pasta, 'en' if q.get('lingua') == 'en' else 'pt', cards), 'Fichas das peças', 'escrever fichas')


def part_cards_r_parar(_, q):
    PC_PARA.set()
    return {'ok': True}


def _pc_uma(q):
    g = _pc_geradas().get(q.get('chave')) or pv.fim('Esta ficha não existe mais.')
    if PC_JOB['rodando']:
        pv.fim('Espere o gerador terminar.')
    return q['chave'], g


def part_cards_r_aprovar(_, q):
    k, g = _pc_uma(q)
    if g['estado'] != 'rascunho':
        pv.fim('Só um rascunho pode ser aprovado.')
    if g['quando'] != q.get('quando'):
        pv.fim('O rascunho mudou depois que você o abriu. Leia de novo.')
    ruins = _pc_escritor().mudou(g)
    if ruins:
        pv.fim('O código mudou desde o rascunho: ' + ', '.join(ruins[:5]) + '. Gere de novo.')
    _pc_poe(k, {**g, 'estado': 'aprovada', 'aprovada_em': time.strftime('%d/%m/%Y %H:%M')})
    return {'ok': True}


def part_cards_r_descartar(_, q):
    _pc_poe(_pc_uma(q)[0], None)
    return {'ok': True}


def _pc_marca():
    try:
        return str(os.stat(os.path.join(PC_PASTA, 'geradas.json')).st_mtime_ns)
    except OSError:
        return ''


def part_cards_r_estado(_, q):
    """The models on disk and the parts of one: the requested one, otherwise the loaded one. With the mark the page already has, the parts are not sent again."""
    s = _dr_sessao()
    ms = _dr_modelos(s, _dr_do_motor(s))
    ligado = next((m['id'] for m in ms if m['carregado']), None) or next((m['id'] for m in ms if s and os.path.basename(m['id']) == os.path.basename(s.modelo)), None)
    r = {'modelos': [{'id': m['id'], 'nome': m['nome'], 'carregado': m['id'] == ligado} for m in ms], 'modelo': None, 'marca': '', 'job': dict(PC_JOB), 'geradas': _pc_marca(), 'erro': '' if ms else 'Não achei nenhum modelo no disco.'}
    m = next((m for i in (q.get('id'), ligado) for m in ms if m['id'] == i), None) or next(iter(ms), None)
    if not m:
        return r
    try:
        marcas = _dr_marcas(m['id'])
        nome = re.sub(r'(-\d{5}-of-\d{5})?\.gguf$', '', os.path.basename(m['id']))
        medidas = _pc_medidas(nome, marcas)
        r['marca'] = hashlib.md5(json.dumps([m['id'], marcas, medidas]).encode()).hexdigest()
        r['id'] = m['id']
        if q.get('marca') != r['marca']:
            x = _pc_modelo(marcas)
            r['modelo'] = {'id': m['id'], 'nome': m['nome'], **x, 'medidas': medidas, 'pasta': _pc_pasta(x['arquitetura'])}
    except (OSError, ValueError, KeyError, struct.error, SystemExit) as e:
        r['erro'] = f'O cabeçalho deste arquivo não pôde ser lido: {e}'
    return r


def part_cards_rotas():
    return {'part_cards_estado': part_cards_r_estado, 'part_cards_fichas': part_cards_r_fichas, 'part_cards_gerar': part_cards_r_gerar, 'part_cards_parar': part_cards_r_parar,
            'part_cards_aprovar': part_cards_r_aprovar, 'part_cards_descartar': part_cards_r_descartar}


def part_cards_ligar(srv):
    global part_cards_SRV
    part_cards_SRV = srv
    srv.SEM_TRAVA.update(part_cards_rotas())
    srv.SO_DONO.update(set(part_cards_rotas()) - {'part_cards_estado', 'part_cards_fichas'})
