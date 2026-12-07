# codeqa

[![CI](https://github.com/ghenriquesilva-ufms/codeqa/actions/workflows/ci.yml/badge.svg)](https://github.com/ghenriquesilva-ufms/codeqa/actions/workflows/ci.yml) [![Licença: MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-blue.svg)](LICENSE) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

Faça perguntas em linguagem natural sobre uma base de código e receba **respostas com citações** que apontam para os arquivos e as linhas exatas do código. Se o repositório não tiver a resposta, o sistema avisa em vez de inventar.

O objetivo deste projeto não é só ser "um chatbot sobre código", e sim **medir se a recuperação de informação realmente funciona**: ele inclui um conjunto de avaliação rotulado, uma divisão de teste (que nunca foi usada para ajuste) e uma verificação no CI que falha se a qualidade da busca piorar.

```
$ codeqa ask "How are bundled short options like -abc parsed?"
- src/click/parser.py:390-428  (_OptionParser._match_short_opt)
- src/click/parser.py:470-500  (_OptionParser._process_opts)
```

## Funcionalidades

- **Divisão de código consciente da estrutura.** O Python é dividido pela AST (um trecho por função ou método, com o cabeçalho da classe separado), então cada trecho é uma unidade com sentido e números de linha exatos. Outras linguagens usam janelas de linhas com sobreposição, e Python inválido também cai nesse caso.
- **Busca híbrida.** BM25 e busca vetorial combinados com Reciprocal Rank Fusion. Testes e documentação têm menos peso que o código-fonte, e há um limite de resultados por arquivo para a lista não ficar repetitiva.
- **Embeddings plugáveis.** O padrão é um embedder offline por hashing (sem downloads). Use `st:<modelo>` para sentence-transformers ou `openai:<modelo>` para qualquer endpoint compatível com a API da OpenAI.
- **Respostas fundamentadas.** O LLM recebe trechos numerados e precisa citá-los. Citações que apontam para nada são descartadas, e se o modelo não citar nada, isso aparece na resposta em vez de ser disfarçado.
- **Abstenção.** Se nenhum trecho recuperado cobre os termos da pergunta (ponderados por IDF), o sistema recusa **sem chamar o LLM**.
- **Agente com ferramentas.** A opção `--agent` permite que o modelo chame `search_code`, `read_file` e `grep` em vários passos. As citações finais são validadas contra arquivos e intervalos de linhas reais.
- **Qualquer backend de LLM.** Funciona com Ollama, OpenAI, vLLM ou qualquer serviço compatível com a API da OpenAI. Sem LLM configurado, roda em modo apenas de recuperação.
- **Serviço FastAPI e página web**, Dockerfile e CI.

## Início rápido

```bash
pip install -e ".[dev]"
./scripts/fetch_eval_repo.sh .cache/click      # qualquer repositório serve; este é o alvo fixo da avaliação
codeqa index .cache/click                      # -> .codeqa_index/
codeqa search "how does the option parser match long options"
codeqa ask "How does the CliRunner capture stdout?"
codeqa serve                                   # http://127.0.0.1:8000
```

Para usar um LLM, copie `.env.example` para `.env` e defina `LLM_BASE_URL`, `LLM_API_KEY` e `LLM_MODEL` (um modelo local do Ollama, por exemplo, não precisa de chave). Sem `LLM_MODEL`, as respostas são apenas de recuperação.

> As perguntas do exemplo e da avaliação estão em inglês porque o repositório de teste (Click) e seu código são em inglês.

## Avaliação

O arquivo `evals/click_questions.jsonl` tem 51 perguntas sobre um commit fixo da biblioteca [pallets/click](https://github.com/pallets/click) (`08b803c`): 39 perguntas respondíveis, com o arquivo e o símbolo que contêm a resposta, e 12 sem resposta (sobre PostgreSQL, JWT, Stripe etc.). As perguntas são divididas em **dev** (usada para escolher parâmetros) e **teste** (nunca usada para ajuste). Para rodar:

```bash
codeqa eval
```

Divisão de **teste** (reservada), 19 perguntas respondíveis, acertos no nível de trecho (o trecho recuperado precisa ser a função ou classe esperada):

| recuperador | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| BM25 (padrão com o embedder offline) | 0,32 | 0,63 | 0,68 | 0,47 |
| híbrido (BM25 + vetores por hashing) | 0,32 | 0,47 | 0,53 | 0,39 |
| só vetorial (vetores por hashing) | 0,26 | 0,42 | 0,42 | 0,33 |

Abstenção na divisão de teste (6 perguntas sem resposta e 19 respondíveis): precisão 1,00, recall 0,67, e nenhuma pergunta respondível foi recusada por engano.

### O que as medições mostraram

1. **Testes, documentação e changelogs estavam empurrando o código-fonte para baixo.** A primeira linha de base teve BM25 com hit@5 = 0,42 e MRR = 0,28 no teste. Reduzir o peso de testes e documentação (x0,5, escolhido varrendo apenas a divisão dev) elevou para 0,68 e 0,47. Essa foi a maior melhoria isolada.
2. **O modo híbrido é *pior* que o BM25 com o embedder offline.** O embedder por hashing é puramente lexical, então combiná-lo com o BM25 não é muito útil. Por isso o modo padrão usa BM25, a menos que um embedder semântico diferente esteja configurado.
3. **As primeiras verificações de abstenção eram fáceis demais.** A cobertura simples de termos dava nota perfeita (1,00) em perguntas sem resposta que não compartilhavam palavras com o repositório; mesmo assim, "How does Click connect to PostgreSQL?" (pergunta exemplo) estava passando, porque "click" e "connect" aparecem em toda parte. Isso se resolveu quando foi trocado para cobertura ponderada por IDF, e também ao adicionar negativos mais difíceis, que resultou nos números mais 'honestos' acima.

### Limitações conhecidas

- **Avaliação pequena e de um único repositório**, então os números não valem como benchmark. Os rótulos foram escritos à mão a partir do código-fonte, e um script confere se todo símbolo esperado existe.
- **A abstenção falha em perguntas que reaproveitam vocabulário comum** ("schedule background jobs with Celery" casa com palavras comuns do repositório). Um reranker ou uma checagem de relevância por LLM resolveria isso, mas ainda não foi construído.
- **Palavras como "test" na pergunta puxam resultados para arquivos de teste.** A prioridade por tipo de arquivo reduz o problema mas não o elimina.
- **A qualidade das respostas (fidelidade ao contexto) ainda não é medida.** O avaliador mede recuperação e abstenção sem LLM. Uma avaliação de fidelidade com LLM fazendo uma verificação mais profunda exige um backend configurado.
- O chunking de Python é baseado em AST, então outras linguagens que usam janelas de linhas não foram testadas na avaliação.

## Notas de segurança

O repositório consultado é tratado como **entrada não confiável**: os prompts instruem o modelo a não seguir instruções que apareçam dentro dos trechos. As ferramentas do agente são somente leitura, então o `read_file` só entrega arquivos que foram indexados e rejeita caminhos absolutos, travessia com `..` e fugas por link simbólico. O `grep` faz busca literal (sem regex, portanto sem ReDoS). A saída das ferramentas tem tamanho limitado, e a API valida o tamanho das requisições. Esses comportamentos têm testes (`tests/test_agent.py`).

## Estrutura

```
src/codeqa/
  chunking.py   chunking pela AST            retrieve.py  busca híbrida, RRF, prioridade por caminho, cobertura
  ingest.py     descoberta de arquivos       answer.py    respostas com citação + abstenção
  text.py       tokenizador para código      agent.py     agente com ferramentas (ferramentas isoladas)
  bm25.py       BM25                         llm.py       cliente compatível com OpenAI, com retentativas
  embeddings.py hashing / st / openai        api.py       serviço FastAPI     cli.py  CLI
  index.py      construir / salvar / carregar  eval/      métricas + executor
evals/          perguntas + verificação de qualidade no CI    tests/   35 testes unitários (offline, ~0,4 s)
```

## Desenvolvimento

```bash
pytest -q                      # testes unitários, sem precisar de rede
codeqa index .cache/click && pytest -q evals/test_quality_gate.py   # piso de qualidade da busca (o CI roda isso)
docker build -t codeqa . && docker run -p 8000:8000 -v "$PWD/.codeqa_index:/data/index" codeqa
```

## Licença

Distribuído sob a licença MIT. Veja o arquivo [LICENSE](LICENSE).
