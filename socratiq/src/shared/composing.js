// Enter also confirms Japanese, Chinese and Korean input, which must not send a
// question. Safari can end the composition first and mark that Enter only with 229.
export const isComposing = event => event.isComposing || event.keyCode === 229;
