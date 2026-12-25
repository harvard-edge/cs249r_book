// Requests a quiz as JSON. Despite the name, it uses the learner's own AI service
// when one is enabled in settings, and the shared gateway otherwise.
import { DEFAULT_PROVIDER } from '../../../configs/env_configs';
import { callCloudflareWithLegacyFormat } from './cloudflareAgent.js'

export async function query_agent_groq_serverless(params) {
  try {
    const response = await callCloudflareWithLegacyFormat(params, DEFAULT_PROVIDER, false);
    return response;
  } catch (error) {
    console.error("Failed to fetch from GROQ:", error);
    throw error;
  }
}
