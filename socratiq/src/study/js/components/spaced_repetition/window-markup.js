// Markup and styles of the flashcard window. Colors that depend on the theme are
// chosen when the window is created.
export function windowMarkup(isDark) {
    const themeClasses = {
      modalBg: isDark ? 'bg-zinc-800' : 'bg-white',
      textPrimary: isDark ? 'text-gray-100' : 'text-gray-900',
      textSecondary: isDark ? 'text-gray-300' : 'text-gray-600',
      textMuted: isDark ? 'text-gray-400' : 'text-gray-500',
      border: isDark ? 'border-zinc-700' : 'border-gray-200',
      bgSecondary: isDark ? 'bg-zinc-700/50' : 'bg-gray-50',
      bgHover: isDark ? 'hover:bg-zinc-600' : 'hover:bg-gray-200',
      bgButton: isDark ? 'bg-zinc-700' : 'bg-gray-100',
      bgButtonHover: isDark ? 'hover:bg-zinc-600' : 'hover:bg-gray-200',
      bgAccent: isDark ? 'bg-blue-900/30' : 'bg-blue-100',
      textAccent: isDark ? 'text-blue-400' : 'text-blue-700',
      bgAccentHover: isDark ? 'hover:bg-blue-800/40' : 'hover:bg-blue-200',
      inputBg: isDark ? 'bg-zinc-700/50' : 'bg-white',
      inputBorder: isDark ? 'border-zinc-600' : 'border-gray-300',
      tagCountBg: isDark ? 'bg-zinc-700' : 'bg-gray-100'
    };

    return `
        <div id="spacedRepetitionModal" class="hidden fixed inset-0 bg-gray-600 bg-opacity-50 h-full w-full z-[9999]">
           
           <div  id="sr-modal-content"
           >

            <div 
                id="sr-modal-content_inner"
                class="relative top-10 mx-auto mb-6 p-3 sm:p-6 w-[90%] max-w-4xl shadow-lg rounded-md ${themeClasses.modalBg}"
               style="max-height: calc(100vh - 80px); background-color: var(--socratiq-bg) !important; color: var(--socratiq-text) !important; display: flex; flex-direction: column;"
                >
                    <!-- Close button -->
      <button id="closeModal_sr" class="absolute top-4 right-4 flex items-center z-10" style="color: #9ca3af !important;">             
    <kbd class="mt-1 px-1 text-xs border">
        ESC
    </kbd>
</button>
                    <div class="grid grid-cols-4 mt-8 gap-4" style="flex: 1; min-height: 0; overflow: hidden;">
                        <!-- Sidebar -->
                        <div id="sr-sidebar" class="col-span-1 border-r max-h-[180px] overflow-y-auto sm:max-h-none ${themeClasses.border} pr-4" style="max-height: 100%; overflow-y: auto;">
                        <!-- Search input -->
                        <div class="relative mb-4">
                            <input type="text" 
                                id="sidebarSearch"
                                class="w-full pl-10 pr-4 py-2 text-sm border rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500" 
                                style="background-color: ${isDark ? '#21262d' : '#ffffff'} !important; color: ${isDark ? '#e6edf3' : '#1f2328'} !important; border-color: ${isDark ? '#30363d' : '#d0d7de'} !important;" 
                                placeholder="Search all...">
                            <svg class="absolute left-3 top-2.5 h-4 w-4 text-blue-500" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="2">
                                <path stroke-linecap="round" stroke-linejoin="round" d="m21 21-5.197-5.197m0 0A7.5 7.5 0 1 0 5.196 5.196a7.5 7.5 0 0 0 10.607 10.607Z" stroke="currentColor"></path>
                            </svg>

                        </div>

                        <!-- Chapters Dropdown -->
                        <div class="mb-6">
                            <button class="w-full flex items-center justify-between px-3 py-2 text-sm text-gray-500 dark:text-gray-400 hover:bg-gray-50 dark:hover:bg-zinc-800/50 rounded-md">
                                <div class="flex items-center gap-2">
                                    <svg class="w-4 h-4 transform transition-transform" data-dropdown="chapters" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 9l-7 7-7-7"></path>
                                    </svg>
                                    <span>Decks</span>
                                </div>
                                <span id="chapterCount" class="text-xs">0</span>
                            </button>
                            <div id="chapterList" class="mt-1 space-y-1" style="max-height: 300px; overflow-y: auto;">
                                <!-- Chapters will be rendered here -->
                            </div>
                        </div>
                        
                        <!-- Tags Dropdown -->
                        <div>
                            <button class="w-full flex items-center justify-between px-3 py-2 text-sm text-gray-500 dark:text-gray-400 hover:bg-gray-50 dark:hover:bg-zinc-800/50 rounded-md">
                                <div class="flex items-center gap-2">
                                    <svg class="w-4 h-4 transform transition-transform" data-dropdown="tags" fill="none" stroke="currentColor" viewBox="0 0 24 24" style="transform: rotate(${window.innerWidth <= 640 ? '0deg' : '180deg'});">
                                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 9l-7 7-7-7"></path>
                                    </svg>
                                    <span>Tags</span>
                                </div>
                                <span id="totalTagCount" class="text-xs">0</span>
                            </button>
                            <div id="tagList" class="mt-1 space-y-1 ${window.innerWidth <= 640 ? 'hidden' : ''}" style="max-height: 200px; overflow-y: auto;">
                                <!-- Tags will be rendered here -->
                            </div>
                        </div>
                    </div>

                    
                        <!-- Updated Main Content Area -->
                        <div
                        id="sr-modal-content-container"
                        class="col-span-3 pl-4 overflow-y-auto"
                        style="max-height: 100%;">
                        <!-- Progress Bar -->
                        <div class="mb-4">
                            <div class="flex justify-between items-center mb-2">
                                <span id=progress-label class="text-sm font-medium">Progress</span>
                                <span id="progressText" class="text-sm ${themeClasses.textSecondary}" style="color: var(--socratiq-text) !important;">0/0 Cards Learned</span>
                            </div>
                            <div class="w-full bg-gray-200 rounded-full h-2.5 dark:bg-gray-700">
                                <div id="progressBar" class="bg-blue-600 h-2.5 rounded-full" style="width: 0%"></div>
                            </div>
                        </div>

                        <!-- Control Buttons -->
                        <div class="flex justify-between mb-4"
                        id="sr-modal-content-container-controls"
                        >
                            <div id="sr-controls-container" class="space-x-2">
                                <button id="showStats" class="px-3 py-2 text-sm ${themeClasses.bgButton} ${themeClasses.bgButtonHover} rounded-md" style="color: var(--socratiq-text) !important;">
                                    Show Stats
                                </button>
                                <button id="showViz" class="px-3 py-2 text-sm ${themeClasses.bgButton} ${themeClasses.bgButtonHover} rounded-md" style="color: var(--socratiq-text) !important;">
                                    Show Interactive UI
                                </button>
                                <button id="startReview" class="px-3 py-2 text-sm ${themeClasses.bgAccent} ${themeClasses.bgAccentHover} ${themeClasses.textAccent} rounded-md" style="color: var(--socratiq-accent) !important;">
                                    Review Cards
                                </button>
                            </div>
                            <button id="showAddCard" class="px-4 py-2 text-sm bg-blue-500 text-white rounded-md hover:bg-blue-600">
                                + New Card
                            </button>
                        </div>

                        <!-- Stats View -->
                        <div id="statsView" class="hidden mb-6 ${themeClasses.bgSecondary} rounded-lg p-4 shadow-sm">
                            <!-- Stats will be rendered here -->
                        </div>

                        <!-- Visualization View -->
                        <div id="flashcardViz" class="hidden mb-6 ${themeClasses.bgSecondary} rounded-lg p-4 shadow-sm">
                            <div class="flex gap-2 mb-4">
                                <button id="viewNetwork" class="px-3 py-1 text-sm rounded-md bg-blue-500 text-white hover:bg-blue-600">Network View</button>
                                <button id="viewHeatmap" class="px-3 py-1 text-sm rounded-md bg-blue-500 text-white hover:bg-blue-600">Activity View</button>
                            </div>
                            <div id="visualization-container" class="w-full h-[500px] relative rounded-lg shadow-lg"></div>
                        </div>

                                 <!-- Dashboard search -->
     <div class="flex items-center justify-between w-full mb-6">
    <div class="relative flex-grow max-w-2xl">
        <input type="text" 
            id="dashboardSearch"
            class="w-full pl-10 pr-4 py-2 text-sm border rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500" 
            style="background-color: ${isDark ? '#21262d' : '#ffffff'} !important; color: ${isDark ? '#e6edf3' : '#1f2328'} !important; border-color: ${isDark ? '#30363d' : '#d0d7de'} !important;" 
            placeholder="Filter cards...">
        <svg class="absolute left-3 top-2.5 h-4 w-4 text-blue-500" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
        </svg>
    </div>
    <div class="flex gap-2 ml-4">
        <!-- Import -->
        <button 
        id="sr-import-btn"
        class="p-2 text-blue-500 hover:text-blue-600 transition-colors" title="Import">
            <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="w-5 h-5">
                <path stroke-linecap="round" stroke-linejoin="round" d="M3 16.5v2.25A2.25 2.25 0 0 0 5.25 21h13.5A2.25 2.25 0 0 0 21 18.75V16.5m-13.5-9L12 3m0 0 4.5 4.5M12 3v13.5" />
            </svg>
        </button>
        <!-- Download -->
        <button id="sr-download-btn" class="p-2 text-blue-500 hover:text-blue-600 transition-colors" title="Download">
            <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="w-5 h-5">
                <path stroke-linecap="round" stroke-linejoin="round" d="M3 16.5v2.25A2.25 2.25 0 0 0 5.25 21h13.5A2.25 2.25 0 0 0 21 18.75V16.5M16.5 12 12 16.5m0 0L7.5 12m4.5 4.5V3" />
            </svg>
        </button>
        <!-- Copy -->
        <button id="copyButton" class="p-2 text-blue-500 hover:text-blue-600 transition-colors" title="Copy">
            <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="w-5 h-5 copy-icon">
                <path stroke-linecap="round" stroke-linejoin="round" d="M15.75 17.25v3.375c0 .621-.504 1.125-1.125 1.125h-9.75a1.125 1.125 0 0 1-1.125-1.125V7.875c0-.621.504-1.125 1.125-1.125H6.75a9.06 9.06 0 0 1 1.5.124m7.5 10.376h3.375c.621 0 1.125-.504 1.125-1.125V11.25c0-4.46-3.243-8.161-7.5-8.876a9.06 9.06 0 0 0-1.5-.124H9.375c-.621 0-1.125.504-1.125 1.125v3.5m7.5 10.375H9.375a1.125 1.125 0 0 1-1.125-1.125v-9.25m12 6.625v-1.875a3.375 3.375 0 0 0-3.375-3.375h-1.5a1.125 1.125 0 0 1-1.125-1.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H9.75" />
            </svg>
            <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="w-5 h-5 check-icon hidden">
                <path stroke-linecap="round" stroke-linejoin="round" d="M4.5 12.75l6 6 9-13.5" />
            </svg>
        </button>
        <!-- Share -->
        <button id="sr-share-btn" class="p-2 text-blue-500 hover:text-blue-600 transition-colors" title="Share">
            <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="w-5 h-5">
                <path stroke-linecap="round" stroke-linejoin="round" d="M7.217 10.907a2.25 2.25 0 1 0 0 2.186m0-2.186c.18.324.283.696.283 1.093s-.103.77-.283 1.093m0-2.186 9.566-5.314m-9.566 7.5 9.566 5.314m0 0a2.25 2.25 0 1 0 3.935 2.186 2.25 2.25 0 0 0-3.935-2.186Zm0-12.814a2.25 2.25 0 1 0 3.933-2.185 2.25 2.25 0 0 0-3.933 2.185Z" />
            </svg>
        </button>
    </div>
</div>

                        <!-- Add Card Form -->
                        <div id="addCardForm" class="hidden space-y-4 mb-6 ${themeClasses.bgSecondary} p-4 rounded-lg">
                            <div>
                                <label id="sr-add-card-question-label" class="block text-sm font-medium ${themeClasses.textPrimary} mb-1">Question</label>
                                <div id="questionEditor" class="min-h-[120px] border rounded-md ${themeClasses.inputBorder}"></div>
                            </div>
                            <div>
                                <label class="block text-sm font-medium ${themeClasses.textPrimary} mb-1">Answer</label>
                                <div class="relative">
                                    <div id="answerEditor" class="min-h-[200px] border rounded-md ${themeClasses.inputBorder}"></div>
                                    <button id="generateAnswer" class="absolute top-2 right-2 p-1.5 text-gray-500 hover:text-blue-800 rounded-md hover:bg-gray-100 dark:hover:bg-zinc-600">
                                        <svg data-slot="icon" fill="none" stroke-width="1.5" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" aria-hidden="true" class="w-5 h-5">
                                            <path stroke-linecap="round" stroke-linejoin="round" d="M9.813 15.904 9 18.75l-.813-2.846a4.5 4.5 0 0 0-3.09-3.09L2.25 12l2.846-.813a4.5 4.5 0 0 0 3.09-3.09L9 5.25l.813 2.846a4.5 4.5 0 0 0 3.09 3.09L15.75 12l-2.846.813a4.5 4.5 0 0 0-3.09 3.09ZM18.259 8.715 18 9.75l-.259-1.035a3.375 3.375 0 0 0-2.455-2.456L14.25 6l1.036-.259a3.375 3.375 0 0 0 2.455-2.456L18 2.25l.259 1.035a3.375 3.375 0 0 0 2.456 2.456L21.75 6l-1.035.259a3.375 3.375 0 0 0-2.456 2.456ZM16.894 20.567 16.5 21.75l-.394-1.183a2.25 2.25 0 0 0-1.423-1.423L13.5 18.75l1.183-.394a2.25 2.25 0 0 0 1.423-1.423l.394-1.183.394 1.183a2.25 2.25 0 0 0 1.423 1.423l1.183.394-1.183.394a2.25 2.25 0 0 0-1.423 1.423Z"></path>
                                        </svg>
                                    </button>
                                </div>
                            </div>
                            
                            <div class="flex justify-end space-x-2">
                                <button id="cancelAdd" class="px-4 py-2 text-sm ${themeClasses.textSecondary} ${themeClasses.bgButtonHover} rounded-md">
                                    Cancel
                                </button>
                                <button id="saveCard" class="px-4 py-2 text-sm bg-blue-500 text-white rounded-md hover:bg-blue-600">
                                   Save Card
        <span class="inline-flex items-center gap-1 ml-2 text-xs" id="save-card-shortcut-hint">
            Ctrl
            ↵
        </span>
                                </button>
                            </div>
                        </div>

                        <!-- Flashcard List -->
                        <div id="flashcardList" class="space-y-4">
                            <!-- Flashcards will be rendered here -->
                        </div>
                    </div>
                </div>
            </div>
                </div>
            </div>
        `;
}

// Scrollbars, the editors and the card grid.
export const windowStyles = `
        #sr-sidebar, #chapterList, #tagList, #cardList {
            /* Thin scrollbar that's almost invisible */
            scrollbar-width: thin;
            scrollbar-color: transparent transparent;
        }

        /* For Webkit browsers (Chrome, Safari, etc.) */
        #sr-sidebar::-webkit-scrollbar,
        #chapterList::-webkit-scrollbar,
        #tagList::-webkit-scrollbar,
        #cardList::-webkit-scrollbar {
            width: 4px;
        }

        #sr-sidebar::-webkit-scrollbar-track,
        #chapterList::-webkit-scrollbar-track,
        #tagList::-webkit-scrollbar-track,
        #cardList::-webkit-scrollbar-track {
            background: transparent;
        }

        #sr-sidebar::-webkit-scrollbar-thumb,
        #chapterList::-webkit-scrollbar-thumb,
        #tagList::-webkit-scrollbar-thumb,
        #cardList::-webkit-scrollbar-thumb {
            background-color: transparent;
            border-radius: 20px;
        }

        /* Show scrollbar on hover */
        #sr-sidebar:hover::-webkit-scrollbar-thumb,
        #chapterList:hover::-webkit-scrollbar-thumb,
        #tagList:hover::-webkit-scrollbar-thumb,
        #cardList:hover::-webkit-scrollbar-thumb {
            background-color: rgba(156, 163, 175, 0.3);
        }

        /* Dark mode support */
        .dark #sr-sidebar:hover::-webkit-scrollbar-thumb,
        .dark #chapterList:hover::-webkit-scrollbar-thumb,
        .dark #tagList:hover::-webkit-scrollbar-thumb,
        .dark #cardList:hover::-webkit-scrollbar-thumb {
            background-color: rgba(255, 255, 255, 0.2);
        }

        .tag-highlight {
            display: inline-block;
            padding: 0 4px;
            margin: 0 2px;
            border-radius: 4px;
            background-color: rgba(var(--socratiq-accent-rgb, 142, 21, 55), 0.1);
            color: var(--socratiq-accent, #8e1537);
            font-weight: 500;
        }
        .dark .tag-highlight {
            background-color: rgba(var(--socratiq-accent-rgb, 142, 21, 55), 0.2);
            color: var(--socratiq-accent, #c77088);
        }

        /* Style both inline and multiline code blocks */
        .ink-mde {
            --ink-code-background-color: rgba(176, 54, 54, 0.1) !important;
            --ink-code-color: #b03636 !important;
            --ink-block-background-color: rgba(176, 54, 54, 0.1) !important;
        }

        .dark .ink-mde {
            --ink-code-background-color: rgba(176, 54, 54, 0.2) !important;
            --ink-code-color: #d45959 !important;
            --ink-block-background-color: rgba(176, 54, 54, 0.2) !important;
        }

        /* Additional styling for inline code */
        .ink-mde .cm-content .cm-inline-code {
            border-radius: 4px;
            padding: 2px 4px;
            font-family: 'Monaco', Courier, monospace;
        }

        /* Style code blocks */
        .ink-mde .cm-content pre {
            background-color: var(--ink-code-background-color) !important;
            color: var(--ink-code-color) !important;
            border-radius: 4px;
            padding: 8px !important;
        }

        .cm-placeholder {
            color: #6b7280 !important;
        }
        .dark .cm-placeholder {
            color: #9ca3af !important;
        }


      #cardList, #flashcardList {
    height: calc(100vh - 180px);
    overflow-x: hidden;
}


                /* Target the main ink-mde container */
                .ink.ink-mde {
                    border: none !important;
                }
                
                /* Target the inner container */
                .ink-mde {
                    border: none !important;
                }
                
                /* Additional specific selectors to ensure no borders */
                .ink.ink-mde .ink-mde-editor {
                    border: none !important;
                }
                
                .ink.ink-mde .cm-editor {
                    border: none !important;
                }

                /* Rest of your existing styles */
                .cm-editor {
                    background: transparent !important;
                    border: none !important;
                    padding: 0 !important;
                }
                
                .cm-editor .cm-scroller {
                    font-family: inherit !important;
                    line-height: 1.5 !important;
                }
                
                .cm-editor .cm-content {
                    padding: 0 !important;
                }
                
                .cm-editor .cm-line {
                    padding: 0 !important;
                }
                
                .editor-separator {
                    border: none;
                    border-top: 1px dashed rgba(100, 116, 139, 0.3);
                    margin: 0.5rem 0;
                }
                
                .dark .editor-separator {
                    border-top-color: rgba(148, 163, 184, 0.2);
                }

                .ink .ink-mde{
                    border: none;
                }

                    .cm-cursor {
        border-left: 1.2px solid currentColor !important;
        border-right: none !important;
        width: 0 !important;
        margin-left: -0.6px;
    }

    .cm-focused .cm-cursor {
        visibility: visible !important;
        animation: blink 1.2s steps(1) infinite !important;
    }

    @keyframes blink {
        50% { visibility: hidden; }
    }

    /* Ensure cursor container is properly positioned */
    .cm-cursorLayer {
        visibility: visible !important;
        position: absolute;
        pointer-events: none;
    }

    /* Ensure editor has proper focus styles */
    .cm-editor.cm-focused {
        outline: none !important;
    }

      .ink-mde:focus-within .cm-placeholder {
            display: none !important;
        }

         .cm-editor.cm-focused .cm-placeholder {
            display: none !important;
        }
           
        
           /* Generate button positioning */
    #generateAnswer {
        position: absolute !important;
        top: 8px !important;
        right: 8px !important;
        z-index: 10 !important;
        color: var(--socratiq-accent, #8e1537) !important;
        background: transparent !important;
    }
            .dark #generateAnswer:hover {
        background: rgba(113, 113, 122, 0.2) !important;
    }
`;
