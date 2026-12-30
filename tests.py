"""Tests without a model: small files made on the spot. Run: python tests.py"""
import json
import os
import re
import shutil
import struct
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

import numpy as np

import live_weights as pv
import tabs
import model_tabs
import live_weights_server as srv



def modelo(camadas=4):
    rng, t = np.random.default_rng(5), {'token_embd.weight': ([256, 9000], 'Q4_K'), 'per_layer_token_embd.weight': ([256, 20000], 'Q4_K'), 'output_norm.weight': ([256], 'F32')}
    for c in range(camadas):
        t.update({f'blk.{c}.attn_gate.weight': ([256, 5000], 'Q8_0'), f'blk.{c}.ffn_down_exps.weight': ([256, 64, 128], 'Q4_K'), f'blk.{c}.attn_norm.weight': ([256], 'F32')})
    return {n: (d, q, rng.integers(1, 256, int(np.prod(d)) // pv.LEITURA[q][0] * pv.LEITURA[q][1], np.uint8).tobytes()) for n, (d, q) in t.items()}


class FichasDasPecas(unittest.TestCase):
    """The Part cards tab with toy GGUFs: header, model split into parts, and the gates that block a measurement from another model."""

    def setUp(self):
        self.m, self.pasta = model_tabs, tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.pasta, True)
        self.nomes, pv.DONO = self.pasta + '/nomes_t', None
        os.makedirs(self.nomes)
        self.dois = [self.gguf(f'Qwen-Q8-0000{k}-of-00002.gguf', ts) for k, ts in ((1, ['token_embd.weight', 'blk.0.attn_q.weight']), (2, ['blk.1.attn_q.weight', 'blk.1.coisa_nova.weight']))]
        self.outro = self.gguf('phi-Q4.gguf', ['blk.0.attn_q.weight'], 'llama')
        lista = [{'id': a, 'nome': n, 'gb': 0, 'tam': os.path.getsize(a)} for a, n in ((self.dois[0], 'Qwen-Q8'), (self.outro, 'phi-Q4'))]
        for alvo, k, v in ((self.m, 'part_cards_SRV', srv), (self.m, 'diff_repair_SRV', srv), (self.m, '_modelos', lambda: lista), (self.m, '_dr_sessao', lambda: None), (tabs, 'tensor_names_PASTA', self.nomes), (tabs, 'tensor_names_ARQ', self.nomes + '/nomes.json')):
            p = patch.object(alvo, k, v)
            p.start()
            self.addCleanup(p.stop)
        self.m._PC_LIDOS.clear()
        self.medir()

    def gguf(self, nome, tensores, arq='qwen4exp'):
        t = lambda s: struct.pack('<Q', len(s.encode())) + s.encode()
        kv = [('general.architecture', struct.pack('<I', 8) + t(arq)), ('tokenizer.ggml.tokens', struct.pack('<IIQ', 9, 8, 3) + t('a') + t('bé') + t('')), ('tokenizer.ggml.scores', struct.pack('<IIQ', 9, 6, 2) + bytes(8))]
        kv += [(f'{arq}.{k}', struct.pack('<II', 4, v)) for k, v in (('block_count', 2), ('ssm.state_size', 128), ('ssm.group_count', 16), ('ssm.time_step_rank', 32), ('hyper_connection.low_rank', 256), ('hyper_connection.count', 4))]
        b = b'GGUF' + struct.pack('<IQQ', 3, len(tensores), len(kv)) + b''.join(t(k) + v for k, v in kv)
        b += b''.join(t(n) + struct.pack('<IQQIQ', 2, 32, 4, 8, 0) for n in tensores)
        with open(os.path.join(self.pasta, nome), 'wb') as f:
            f.write(b + bytes(64))
        return os.path.join(self.pasta, nome)

    def medir(self, modelo='Qwen-Q8', arqs=None):
        tot = {'n': 10, 'original': 8, 'atual': 3, 'perdas': 6, 'ganhos': 1, 'p': .1}
        p = {'attn_q.weight': {'efeito': 'Colapso', 'certeza': 'alta', 'quando': '25/12 02:10', 'teste': {'A': {'total': tot}, 'C': {'assunto': 'tabela'}}}, 'token_embd.weight': {'efeito': 'Teste incompleto', 'certeza': 'baixa', 'quando': '25/12', 'teste': {'A': {'erro': 'caiu'}}},
             'coisa_nova.weight': {'efeito': 'Sem teste neste modelo', 'certeza': 'baixa', 'quando': '', 'teste': {}}}
        plano = {'attn_q.weight': {'alvos': ['blk.1.attn_q.weight']}, 'token_embd.weight': {'alvos': ['token_embd.weight']}, 'coisa_nova.weight': {'alvos': []}}
        for a, x in (('nomes.json', {'nomes': p}), ('regras.json', {'identidade': [[a, os.stat(a).st_size, os.stat(a).st_mtime_ns] for a in arqs or self.dois[1:]], 'plano': plano})):
            with open(self.nomes + '/' + a, 'w', encoding='utf-8') as f:
                json.dump(x, f)
        with open(self.nomes + '/.modelo', 'w') as f:
            f.write(modelo)

    def pede(self, **q):
        return self.m.part_cards_r_estado(None, q)

    def test_le_o_modelo_em_partes(self):
        r = self.pede(id=self.dois[0])
        m = r['modelo']
        self.assertEqual([t[0] for t in m['tensores']], ['token_embd.weight', 'blk.0.attn_q.weight', 'blk.1.attn_q.weight', 'blk.1.coisa_nova.weight'])
        self.assertEqual((m['arquitetura'], m['camadas'], m['tensores'][0][1:], r['erro']), ('qwen4exp', 2, ['Q8_0', [32, 4]], ''))
        self.assertEqual(m['cortes'], {'canais_qkv': 8192, 'canais_v': 4096, 'cabecas_v': 32, 'posto_hc': 256, 'canais_hc': 4})
        self.assertIsNone(self.pede(id=self.dois[0], marca=r['marca'])['modelo'])                    # nothing changed: the tensors are not sent again

    def test_medida_so_deste_modelo(self):
        g = {x['tipo']: x for x in self.pede(id=self.dois[0])['modelo']['medidas']}
        self.assertEqual(set(g), {'attn_q', 'token_embd'})                                           # a tensor without a test does not go in
        self.assertEqual((g['attn_q']['alvos'], g['attn_q']['lotes']['A']['atual'], g['attn_q']['erro']), (['blk.1.attn_q.weight'], 3, None))
        self.assertEqual((g['token_embd']['lotes'], g['token_embd']['erro']), ({}, 'caiu'))
        self.assertEqual(self.pede(id=self.outro)['modelo']['medidas'], [])
        self.medir('phi-Q4')                                                                         # the name matches, the measured file does not
        self.assertEqual(self.pede(id=self.outro)['modelo']['medidas'], [])
        self.medir()
        os.utime(self.dois[1], ns=(1, 1))                                                            # file replaced after the measurement
        self.assertEqual(self.pede(id=self.dois[0])['modelo']['medidas'], [])

    def test_sem_escolha_abre_o_carregado(self):
        with patch.object(self.m, '_dr_do_motor', lambda s: self.m._dr_ids([self.outro])):
            r = self.pede()
        self.assertEqual((r['id'], [m['carregado'] for m in r['modelos']]), (self.outro, [False, True]))

    def test_arquivo_ruim_avisa(self):
        with open(self.outro, 'r+b') as f:
            f.truncate(60)
        r = self.pede(id=self.outro)
        self.assertIsNone(r['modelo'])
        self.assertIn('não pôde ser lido', r['erro'])

    def test_fichas(self):
        F = self.m.part_cards_r_fichas(None, {})
        self.assertGreater(len(F['fichas']), 40)
        self.assertTrue(all(c['medido'] is None for c in F['fichas'].values()))                      # a measurement never lives in the card
        for c in F['fichas'].values():
            for k in ('le', 'escreve', 'pegada', 'conta', 'esperado', 'cuidado'):
                self.assertTrue(c[k]['fonte'] and all(i in F['fontes'] for i in c[k]['fonte']), (c['nome'], k))

    def test_ver_nao_escreve(self):
        self.m.part_cards_ligar(srv)
        r = set(self.m.part_cards_rotas())
        self.assertFalse({'part_cards_estado', 'part_cards_fichas'} & srv.SO_DONO)
        self.assertTrue(r - {'part_cards_estado', 'part_cards_fichas'} <= srv.SO_DONO)
        self.assertLessEqual(r, srv.SEM_TRAVA)

    # ------------------------------------------------------------ gerador
    def modelo_falso(self, modo='certo', espera=0):
        """Fake server in the OpenAI format: builds the card from the lines of the request itself. corrige: gets the first one wrong; teima: always gets it wrong."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        def ficha(pedido, ruim):
            uso = re.search(r'Linhas em que ele entra na conta: (\w+)', pedido)[1]
            linha = re.search(r'^' + uso + r'\| (.*)$', pedido, re.M)[1]
            tipo = re.search(r'^Tensor: (\S+)', pedido, re.M)[1]
            fs = [{'linha': 'Z99999' if ruim else uso, 'trecho': linha.strip()}]
            return {'nome': f'Papel de {tipo}', 'familia': 'Apoio', 'le': {'texto': 'O vetor que chega no bloco.', 'fontes': fs}, 'escreve': {'no_vetor': 'não', 'texto': 'Só ajusta a escala do que o bloco vai ler.', 'fontes': fs},
                    'pegada': {'tipo': 'nenhuma', 'texto': 'Não guarda nada.', 'fontes': fs}, 'conta': {'texto': 'saída = W · x', 'fontes': fs},
                    'esperado': {'mexe_em': 'a escala (multiplicar a peça inteira)', 'subir': 'A saída cresce.', 'descer': 'A saída diminui.', 'zerar': 'O bloco lê zero.', 'fontes': fs},
                    'cuidado': {'texto': 'Mexe em tudo o que o bloco lê.', 'fontes': fs}, 'nao_confirmado': []}

        def sobe(porta=0, modo='certo', espera=0):
            """(server, address). servidor.modo changes the behavior; servidor.pedidos stores the messages received."""
            class P(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_GET(self):
                    self.manda(json.dumps({'data': [{'id': 'modelo-de-mentira'}]}).encode())

                def manda(self, b):
                    self.send_response(200)
                    self.send_header('Content-Length', str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)

                def do_POST(self):
                    q = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    s.pedidos.append(q['messages'])
                    t = 'Aqui está {a ficha}:\n' + json.dumps(ficha(q['messages'][0]['content'], s.modo == 'teima' or s.modo == 'corrige' and len(q['messages']) == 1), ensure_ascii=False)
                    self.send_response(200)
                    self.end_headers()
                    try:
                        for i in range(0, len(t), 200):
                            self.wfile.write(b'data: ' + json.dumps({'choices': [{'delta': {'content': t[i:i + 200]}}]}).encode() + b'\n\n')
                            self.wfile.flush()
                            time.sleep(s.espera)
                        self.wfile.write(b'data: [DONE]\n\n')
                    except OSError:
                        s.cortados += 1
            s = ThreadingHTTPServer(('127.0.0.1', porta), P)
            s.modo, s.espera, s.pedidos, s.cortados = modo, espera, [], 0
            threading.Thread(target=s.serve_forever, daemon=True).start()
            return s, f'http://127.0.0.1:{s.server_address[1]}'

        s, u = sobe(0, modo, espera)
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)
        p = patch.object(srv, '_api', lambda: u)
        p.start()
        self.addCleanup(p.stop)
        return s

    MOTOR = {'src/models/qwen4exp_model/weights.cpp': '''
LayerWeights Layer(const std::string& p) {
  LayerWeights l;
  l.nova = Get(p + "coisa_nova.weight", 32, 4);
  l.solta = Get(p + "sem_uso.weight", 32, 4);
  const TensorRef junto = Get(p + "duas_juntas.weight", 32, 8);
  l.uma = Slice(junto, 0, 4);
  return l;
}
''', 'src/models/qwen4exp_model/reference.cpp': '''
void Escala(std::span<const float> w, std::span<const float> x, std::span<float> y) {
  for (int i = 0; i < 4; ++i) {
    y[i] = w[i] * x[i];
  }
}

void Bloco(const LayerWeights& l, std::span<const float> x) {
  Escala(l.nova, x, y);
  const auto* u = static_cast<const float*>(l.uma.data);
  y[0] += u[0];
}
''', 'src/models/outro_model/reference.cpp': '''
void Outro(const LayerWeights& l) {
  y = l.nova * 99;
}
''', 'tests/nova_test.cpp': 'void T() {\n  Escala(l.nova, a, b);\n}\n', 'src/llama-arch.cpp': '    { LLM_TENSOR_NOVA_NORM, "blk.%d.nova_norm" },\n',
             'src/models/phi9.cpp': '''
void phi9::load() {
        layer.nn = create_tensor(tn(LLM_TENSOR_NOVA_NORM, "weight", i), {n_embd}, 0);
}

phi9::graph::graph() {
    cur = build_norm(inpL,
            model.layers[il].nn, NULL,
            LLM_NORM_RMS, il);
}
'''}

    def motor(self, arqs=None):
        r = self.pasta + '/motor'
        for a, x in (arqs or self.MOTOR).items():
            os.makedirs(os.path.dirname(f'{r}/{a}'), exist_ok=True)
            with open(f'{r}/{a}', 'w', encoding='utf-8') as f:
                f.write(x)
        self.pc = self.pasta + '/pc'
        if not os.path.isdir(self.pc):
            shutil.copytree(self.m.PC_PASTA, self.pc)
            if os.path.exists(self.pc + '/geradas.json'):
                os.remove(self.pc + '/geradas.json')
            p = patch.object(self.m, 'PC_PASTA', self.pc)
            p.start()
            self.addCleanup(p.stop)
        return r

    def espera_job(self):
        for _ in range(400):
            if not self.m.PC_JOB['rodando']:
                return
            time.sleep(.02)
        self.fail('o gerador nao terminou')

    def gerar(self, **q):
        self.m.part_cards_r_gerar(None, {'id': self.dois[0], 'pasta': self.pasta + '/motor', **q})
        self.espera_job()
        return self.m.part_cards_r_fichas(None, {})['geradas']

    def test_busca_segue_o_fio(self):
        w = self.m._pc_escritor()
        c = w.Codigo(self.motor())
        self.assertNotIn('tests/nova_test.cpp', c.arqs)
        onde = lambda arq, t: {f'{os.path.basename(p)}:{c.arqs[p][i].strip()}' for p, i in w.procura(c, arq, t)['usos']}
        self.assertEqual(onde('qwen4exp', 'coisa_nova'), {'reference.cpp:Escala(l.nova, x, y);', 'reference.cpp:y[i] = w[i] * x[i];'})          # goes into the function, and never into the other architecture's code
        self.assertEqual(onde('qwen4exp', 'duas_juntas'), {'reference.cpp:const auto* u = static_cast<const float*>(l.uma.data);', 'reference.cpp:y[0] += u[0];'})
        self.assertEqual(onde('phi9', 'nova_norm'), {'phi9.cpp:model.layers[il].nn, NULL,'})                                               # estilo llama.cpp: nome -> simbolo -> campo
        for arq, t, frase in (('qwen4exp', 'nunca_vi', 'não aparece'), ('qwen4exp', 'sem_uso', 'não a conta'), ('phi9', 'coisa_nova', 'não a conta')):
            with self.assertRaisesRegex(w.SemCodigo, frase):
                w.procura(c, arq, t)

    def test_conferencia_recusa(self):
        w = self.m._pc_escritor()
        c, F = w.Codigo(self.motor()), self.m._pc_cards()
        a = w.procura(c, 'qwen4exp', 'coisa_nova')
        ts, pg = w.trechos(c, a), w.pegadas_de(F)
        texto, usos = w.pedido('coisa_nova', 'qwen4exp', [32, 4], a, ts, pg)
        por = {l.strip(): f'{t["letra"]}{n}' for t in ts for n, l in t['linhas'].items()}
        uso, fora = 'Escala(l.nova, x, y);', 'y[0] += u[0];'
        self.assertIn(por[uso], usos)
        self.assertIn(por[uso] + '|   ' + uso, texto)
        fonte = lambda l=uso, tr=None: [{'linha': por.get(l, l), 'trecho': l if tr is None else tr}]
        def boa(**k):
            q = {'nome': 'Escala nova', 'familia': 'Apoio', 'nao_confirmado': [], **{x: {'texto': 'Um texto.', 'fontes': fonte()} for x in ('le', 'escreve', 'pegada', 'conta', 'cuidado')},
                 'esperado': {'mexe_em': w.MEXE[0], 'subir': 'Cresce.', 'descer': 'Diminui.', 'zerar': 'Some.', 'fontes': fonte()}}
            q['escreve']['no_vetor'], q['pegada']['tipo'] = 'não', 'nenhuma'
            for x, v in k.items():
                q[x] = {**q[x], **v} if isinstance(v, dict) else v
            return w.confere(q, ts, usos, pg, ['Saída de palavras'])
        f, fontes, erros = boa()
        self.assertEqual(erros, [])
        self.assertEqual((fontes, f['conta']['fonte']), ([{'arquivo': 'src/models/qwen4exp_model/reference.cpp', 'linha': 9, 'trecho': uso}], [0]))
        for k, frase in (({'le': {'fontes': fonte('A9999')}}, 'não está no código'), ({'le': {'fontes': fonte(uso, 'y = inventado();')}}, 'não é o que está escrito'), ({'le': {'fontes': []}}, 'nenhuma linha'),
                         ({'conta': {'fontes': fonte(fora)}}, 'usa o tensor'), ({'cuidado': {'texto': 'Foi medido: cai 30%.'}}, 'nada foi medido'), ({'pegada': {'tipo': 'inventada'}}, 'opções'), ({'familia': 'X'}, 'opções'),
                         ({'nome': 'Saída de palavras'}, 'outra peça'), ({'esperado': {'zerar': ''}}, 'falta o texto'), ({'nao_confirmado': 'nada'}, 'lista'), ({'conta': None}, 'falta o campo'), ({'le': {'texto': 'x' * 300}}, 'longo')):
            self.assertTrue(any(frase in e for e in boa(**k)[2]), (k, frase))

    def test_gera_aprova_descarta(self):
        s = self.modelo_falso('corrige')
        self.motor()
        g = self.gerar(tipo='coisa_nova')
        x = g['qwen4exp|coisa_nova']
        self.assertEqual((x['estado'], x['tentativas'], x['escrita_por'], x['erros'], self.m.PC_JOB['erro']), ('rascunho', 2, 'modelo-de-mentira', [], ''))
        self.assertIn('Z99999 não está no código', s.pedidos[1][2]['content'])                          # the second attempt receives the reason for the refusal
        self.assertEqual({a: x['fontes'][0][a] for a in ('arquivo', 'linha')}, {'arquivo': 'src/models/qwen4exp_model/reference.cpp', 'linha': 9})
        self.assertNotIn('coisa_nova', self.m._pc_cards()['fichas'])                                    # the handwritten ones do not change
        q = {'chave': 'qwen4exp|coisa_nova', 'quando': x['quando']}
        with self.assertRaises(SystemExit):
            self.m.part_cards_r_aprovar(None, {**q, 'quando': 'outra hora'})
        arq = self.pasta + '/motor/src/models/qwen4exp_model/reference.cpp'
        with open(arq, encoding='utf-8') as f:
            certo = f.read()
        with open(arq, 'w', encoding='utf-8') as f:
            f.write('\n' + certo)
        with self.assertRaises(SystemExit):                                                             # the code moved by one line: the citation is no longer valid
            self.m.part_cards_r_aprovar(None, q)
        with open(arq, 'w', encoding='utf-8') as f:
            f.write(certo)
        self.m.part_cards_r_aprovar(None, q)
        self.assertEqual(self.m._pc_geradas()[q['chave']]['estado'], 'aprovada')
        with self.assertRaises(SystemExit):
            self.gerar(tipo='coisa_nova')                                                               # an approved one is not replaced without discarding it
        self.m.part_cards_r_descartar(None, q)
        self.assertEqual(self.m._pc_geradas(), {})

    def test_teimoso_e_recusado(self):
        s = self.modelo_falso('teima')
        self.motor()
        x = self.gerar(tipo='coisa_nova')['qwen4exp|coisa_nova']
        self.assertEqual((x['estado'], x['ficha'], len(s.pedidos)), ('recusada', None, 2))
        self.assertTrue(x['erros'])
        with self.assertRaises(SystemExit):
            self.m.part_cards_r_aprovar(None, {'chave': 'qwen4exp|coisa_nova', 'quando': x['quando']})

    def test_todas_e_sem_codigo(self):
        s = self.modelo_falso()
        self.motor()
        self.dois[1] = self.gguf('Qwen-Q8-00002-of-00002.gguf', ['blk.1.coisa_nova.weight', 'blk.1.nunca_vi.weight', 'blk.1.duas_juntas.weight'])
        g = self.gerar()
        self.assertEqual({k: x['estado'] for k, x in g.items()}, {'qwen4exp|coisa_nova': 'rascunho', 'qwen4exp|nunca_vi': 'sem código', 'qwen4exp|duas_juntas': 'rascunho'})
        self.assertEqual(len(s.pedidos), 2)                                                             # without code, the model is not even called
        self.gerar()
        self.assertEqual(len(s.pedidos), 2)                                                             # a finished draft is not redone

    def test_recusas_e_parar(self):
        s = self.modelo_falso(espera=.2)
        self.motor()
        for q in ({'tipo': 'attn_q'}, {'tipo': 'nao_existe'}, {'pasta': '/nao/existe'}, {'id': 'x'}):
            with self.assertRaises(SystemExit, msg=q):
                self.gerar(**q)
        with patch.object(self.m, '_dr_sessao', lambda: types.SimpleNamespace(modelo=self.dois[0], tensores={}, est={'editados': {'x': 1}})), self.assertRaises(SystemExit):
            self.gerar(tipo='coisa_nova')
        self.assertEqual((s.pedidos, pv.ocupado()), ([], ''))
        self.m.part_cards_r_gerar(None, {'id': self.dois[0], 'pasta': self.pasta + '/motor', 'tipo': 'coisa_nova'})
        self.assertIn('Fichas das peças', pv.ocupado())
        while not s.pedidos:
            time.sleep(.01)
        self.m.part_cards_r_parar(None, {})
        self.espera_job()
        self.assertEqual((self.m._pc_geradas(), self.m.PC_JOB['erro'], pv.ocupado()), ({}, '', ''))

    def test_modelo_fora_do_ar(self):
        self.motor()
        with patch.object(srv, '_api', lambda: 'http://127.0.0.1:9'):
            self.assertEqual(self.gerar(tipo='coisa_nova'), {})
        self.assertTrue(self.m.PC_JOB['erro'].startswith('O modelo não respondeu. Veja se há um modelo carregado'), self.m.PC_JOB['erro'])

    def test_pasta_sugerida_pela_arquitetura(self):
        outra = tempfile.mkdtemp()
        with open(outra + '/x.py', 'w') as f:
            f.write("ARQ = 'so_da_primeira'\n# parecida com 'outra_qualquer'\nX = 1  // 'outra_qualquer'\n")
        self.m._PC_PASTAS.clear()
        self.addCleanup(self.m._PC_PASTAS.clear)
        with patch.object(self.m, 'PC_MOTORES', (outra, '/nao/existe', self.pasta)):
            os.makedirs(outra + '/k', exist_ok=True)
            os.replace(outra + '/x.py', outra + '/k/x.py')
            self.assertEqual((self.m._pc_pasta('so_da_primeira'), self.m._pc_pasta('outra_qualquer')), (outra, self.pasta))


if __name__ == '__main__':
    unittest.main(warnings='ignore')
