import numpy as np
import wikipediaapi
wiki = wikipediaapi.Wikipedia(
    user_agent='rag-project',
    language='en'
)

def get_sections(section):
    title = []
    for s in section:
        if len(s.text) > 200:
            title.append(s.title)
        title += get_sections(s.sections)
    return title

def retrieve(query, model, top_k=2, text_length = 1000):
    top_k -= 1
    res = wiki.search(query, limit=1)
    page = list(res.pages.items())[0][1]
    titles = get_sections(page.sections)
    # titles = [s.title for s in page.sections]
    title_embedding = model.encode(titles)

    # for title, page in res.pages.items():
    #     sect = []
    #     for s in page.sections:
    #         sect.apppend(s.title)
        
    query_embedding = model.encode([query])[0]

    scores = np.dot(title_embedding, query_embedding)
    top_indices = np.argsort(scores)[-top_k:][::-1]
    # import pdb;pdb.set_trace()
    print(f"selected page: {list(res.pages.items())[0][0]}")
    print(f"selected section: {[titles[top_indices[i]] for i in range(top_k)]}")
    return [page.section_by_title(titles[0]).text[:text_length]] + [page.section_by_title(titles[i]).text[:text_length] for i in top_indices]