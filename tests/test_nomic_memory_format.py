from agent.memory.embedding.provider import OpenAIEmbeddingProvider


def test_nomic_formats_documents_and_queries_separately(monkeypatch):
    provider = OpenAIEmbeddingProvider(model='nomic-embed-text', api_key='local', dimensions=768)
    calls = []

    def fake(inputs):
        calls.append(inputs)
        count = len(inputs) if isinstance(inputs, list) else 1
        return {'data': [{'index': i, 'embedding': [1.0]} for i in range(count)]}

    monkeypatch.setattr(provider, '_call_api', fake)
    provider.embed('car maintenance')
    provider.embed_query('vehicle service')
    provider.embed_batch(['one', 'two'])
    assert calls == ['search_document: car maintenance', 'search_query: vehicle service',
                     ['search_document: one', 'search_document: two']]
