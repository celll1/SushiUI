export function showsTrainingRewiring(architecture: string, method: string): boolean {
  return method === 'lora' || method === 'full_finetune'
    || (architecture === 'moss_image' && method === 'relora');
}

export function supportsHybridTraining(architecture: string, method: string): boolean {
  return method === 'full_finetune'
    || (architecture === 'moss_image' && (method === 'lora' || method === 'relora'));
}
