import {BASEURL} from '../../../configs/env_configs.js';

// Legacy index clients expect undefined on failure. Keep passage text and
// authorization headers out of diagnostics.
async function queryIndex(path, text, token) {
    try {
        const response = await fetch(BASEURL + path, {
            method: 'POST',
            headers: {'Content-Type': 'application/json', Authorization: 'Bearer ' + token},
            body: JSON.stringify({text}),
        });
        if (!response.ok) throw new Error('HTTP status ' + response.status);
        return await response.json();
    } catch (error) {
        console.error('Failed to fetch:', error);
    }
}

export const retrieve_indexed_data = (text, token) => queryIndex('/api/query-pinecone', text, token);
export const retrieve_indexed_data_azure = (text, token) => queryIndex('api/query-lance_azure', text, token);
export const retrieve_indexed_data_azure_index = (text, token) => queryIndex('api/query_index-lance_azure', text, token);
