import * as d3 from 'd3';
import { enableTooltip } from '../tooltip/tooltip.js';

import { generateProgressReport } from '../progressReport/progressReport.js';
import { getDBInstance } from '../../libs/utils/indexDb.js';
import { getAllChapterMapEntries } from '../../libs/utils/tocExtractor.js';
import { escapeSidebarText } from '../../utils/sanitize.js';
import { TAXONOMY_GROUPS, resolveChapterTaxonomy } from '../../../../src_shared/taxonomy-map.js';

let modalInstance = null;

// The knowledge graph window: a radial tree and a list of the pages and headings
// that the reader has visited. Selected items can be turned into a quiz.
// index.js opens it.
export class KnowledgeGraph {
    constructor() {
        this.width = window.innerWidth * 0.9;
        this.height = window.innerHeight * 0.8;
        this.nodes = [];
        this.links = [];
        this.simulation = null;
        this.currentZoomLevel = 0;
        this.tieredData = {};
        this.selectedNodes = new Set();
        
        this.ZOOM_LEVEL_CONFIG = {
            0: {
                maxLevel: 1,
                description: "Major Topics",
                nodeSize: "large",
                showDetails: false,
                maxNodes: 50
            },
            1: {
                maxLevel: 2,
                description: "Topics + Sections",
                nodeSize: "medium",
                showDetails: "minimal",
                maxNodes: 200
            },
            2: {
                maxLevel: 3,
                description: "Topics + Sections + Subsections", 
                nodeSize: "small",
                showDetails: "moderate",
                maxNodes: 500
            },
            3: {
                maxLevel: 4,
                description: "Full Content Structure",
                nodeSize: "tiny",
                showDetails: "full",
                maxNodes: 1000
            }
        };
        
        this.MAX_NODES_PER_LEVEL = 1000;
        this.VIEWPORT_BUFFER = 200; // Pixels outside the viewport
        
        this.colors = {
            chapter: '#560d22',
            section: '#8e1537',
            selected: '#dfaab8',
            chapterLink: '#cbd5e0',
            linkGreen: '#48bb78',
            linkYellow: '#ecc94b',
            linkRed: '#f56565',
            linkBlue: '#8e1537',
            // Colors by page topic.
            domainColors: {
                F: '#2563eb',
                S: '#7c3aed',
                P: '#059669',
                Q: '#d97706',
                T: '#dc2626',
                'example.com': '#560d22',
                'github.com': '#24292e',
                'stackoverflow.com': '#f48024',
                'default': '#8e1537'
            }
        };
    }

    getDomainColor(domain = '', url = '') {
        const domainStr = String(domain || '').trim();
        const groupPrefix = domainStr.match(/^([FSPQT])(?:\s*·|$)/)?.[1];
        if (groupPrefix && this.colors.domainColors[groupPrefix]) {
            return this.colors.domainColors[groupPrefix];
        }
        if (groupPrefix && TAXONOMY_GROUPS[groupPrefix]?.color) {
            return TAXONOMY_GROUPS[groupPrefix].color;
        }
        const tax = resolveChapterTaxonomy(url || domainStr);
        if (tax?.primaryGroup && this.colors.domainColors[tax.primaryGroup]) {
            return this.colors.domainColors[tax.primaryGroup];
        }
        return this.colors.domainColors[domainStr] || this.colors.domainColors.default;
    }

    getNodeColor(d) {
        const nodeData = d?.data || d || {};
        const nodeId = nodeData.id;
        if (nodeId && this.selectedNodes.has(nodeId)) {
            return '#ffd700';
        }
        if (nodeData.isTruncated) {
            return '#ff6b6b';
        }
        const url = nodeData.url || nodeData.pageUrl || '';
        const domain = nodeData.domain || '';
        const tax = resolveChapterTaxonomy(url);
        const isTaxonomyDomain = /^[FSPQT](?:\s*·|$)/.test(String(domain).trim());
        if (tax || isTaxonomyDomain) {
            return this.getDomainColor(domain, url);
        }
        if (d?.children) {
            return '#8e1537';
        }
        return '#999';
    }

    async getChapterSummaries() {
        try {
            const dbManager = await getDBInstance();
            if (!dbManager) {
                throw new Error('Database not initialized');
            }
            
            const summaries = {};
            const allSummaries = await dbManager.getAll('chapterSummaries');
            
            allSummaries.forEach(summary => {
                summaries[summary.chapterId] = summary;
            });
            
            return summaries;
        } catch (error) {
            console.error('Error getting chapter summaries:', error);
            return {};
        }
    }

    async initData() {
        const savedSelectedNodes = localStorage.getItem('knowledgeGraphSelectedNodes');
        if (savedSelectedNodes) {
            this.selectedNodes = new Set(JSON.parse(savedSelectedNodes));
        }
        
        this.treeData = await this.buildHierarchicalTreeData();
        
    }

    async buildHierarchicalTreeData(showAllPages = false, forListView = false) {
        
        const allTOCEntries = await getAllChapterMapEntries();
        
        const defaultExpanded = Boolean(forListView && typeof window !== 'undefined' && !Boolean(window.matchMedia?.('(max-width: 640px)')?.matches));
        const root = {
            name: "Knowledge Graph",
            children: [],
            level: 0,
            id: "root",
            pageUrl: "",
            pageTitle: "",
            domain: "",
            position: 0,
            isExpanded: defaultExpanded,
            content: ''
        };
        
        // The list view shows every page and heading level. The radial tree is limited to
        // keep it fast.
        const MAX_PAGES = (showAllPages || forListView) ? allTOCEntries.length : 6;
        allTOCEntries.slice(0, MAX_PAGES).forEach(pageEntry => {
            const pageNode = {
                name: pageEntry.title,
                children: [],
                level: 0,
                id: `page-${pageEntry.url}`,
                pageUrl: pageEntry.url,
                pageTitle: pageEntry.title,
                domain: pageEntry.domain,
                position: 0,
                isExpanded: defaultExpanded,
                content: pageEntry.content || ''
            };
            
            this.buildPageHierarchy(pageEntry.tocData, pageNode, forListView);
            
            if (pageNode.children.length > 0) {
                root.children.push(pageNode);
            }
        });

        if (!showAllPages && allTOCEntries.length > MAX_PAGES) {
            const truncatedPageNode = {
                name: `... ${allTOCEntries.length - MAX_PAGES} more pages`,
                children: [],
                level: 0,
                id: 'truncated-pages',
                pageUrl: '',
                pageTitle: '',
                domain: '',
                position: 0,
                isExpanded: false,
                isTruncated: true,
                content: ''
            };
            root.children.push(truncatedPageNode);
        }
        
        return root;
    }

    buildPageHierarchy(tocData, parentNode, forListView = false) {
        const defaultExpanded = Boolean(forListView && typeof window !== 'undefined' && !Boolean(window.matchMedia?.('(max-width: 640px)')?.matches));
        const stack = [{ node: parentNode, level: 0 }];
        const MAX_LEVEL = forListView ? 6 : 2;
        const MAX_CHILDREN = forListView ? 1000 : 5;
        
        const filteredTocData = this.filterDuplicateHeadings(tocData);
        
        filteredTocData.forEach(heading => {
            if (heading.level > MAX_LEVEL) {
                return;
            }

            const headingNode = {
                name: heading.text,
                children: [],
                level: heading.level,
                id: `${parentNode.pageUrl}#${heading.id}`,
                pageUrl: parentNode.pageUrl,
                pageTitle: parentNode.pageTitle,
                domain: parentNode.domain,
                position: heading.position,
                isExpanded: defaultExpanded,
                isTruncated: false,
                content: heading.content || ''
            };

            while (stack.length > 1 && stack[stack.length - 1].level >= heading.level) {
                stack.pop();
            }
            
            const currentParent = stack[stack.length - 1].node;
            
            if (currentParent.children.length >= MAX_CHILDREN) {
                if (!currentParent.children.some(child => child.isTruncated)) {
                    const truncatedNode = {
                        name: `... ${this.countRemainingChildren(tocData, heading.position)} more`,
                        children: [],
                        level: heading.level,
                        id: `${parentNode.pageUrl}#truncated-${currentParent.children.length}`,
                        pageUrl: parentNode.pageUrl,
                        pageTitle: parentNode.pageTitle,
                        domain: parentNode.domain,
                        position: heading.position,
                        isExpanded: false,
                        isTruncated: true,
                        content: ''
                    };
                    currentParent.children.push(truncatedNode);
                }
                return;
            }
            
            currentParent.children.push(headingNode);
            
            stack.push({ node: headingNode, level: heading.level });
        });
    }

    filterDuplicateHeadings(tocData) {
        // Navigation headings and other headings that carry no content.
        const duplicatePatterns = [
            /^table\s+of\s+contents$/i,
            /^toc$/i,
            /^navigation$/i,
            /^nav$/i,
            /^menu$/i,
            /^sidebar$/i,
            /^footer$/i,
            /^header$/i,
            /^skip\s+to\s+content$/i,
            /^skip\s+navigation$/i,
            /^breadcrumb/i,
            /^back\s+to\s+top$/i,
            /^scroll\s+to\s+top$/i,
            /^page\s+contents$/i,
            /^contents$/i,
            /^index$/i,
            /^site\s+map$/i,
            /^sitemap$/i
        ];
        
        // Headings already seen on this page.
        const seenHeadings = new Set();
        const filteredData = [];
        
        for (const heading of tocData) {
            const headingText = heading.text.trim().toLowerCase();
            
            const isDuplicatePattern = duplicatePatterns.some(pattern => pattern.test(headingText));
            if (isDuplicatePattern) {
                continue;
            }
            
            // Repeated heading.
            if (seenHeadings.has(headingText)) {
                continue;
            }
            
            // Very short headings are usually navigation.
            if (headingText.length < 3) {
                continue;
            }
            
            // Headings with only numbers or symbols.
            if (/^[\d\s\-_\.]+$/.test(headingText)) {
                continue;
            }
            
            seenHeadings.add(headingText);
            filteredData.push(heading);
        }
        
        return filteredData;
    }

    countRemainingChildren(tocData, currentPosition) {
        let count = 0;
        let foundCurrent = false;
        
        for (const heading of tocData) {
            if (heading.position === currentPosition) {
                foundCurrent = true;
                continue;
            }
            if (foundCurrent && heading.position > currentPosition) {
                count++;
            }
        }
        
        return count;
    }

    showLoader() {
        if (this.loader) return;
        
        this.loader = document.createElement('div');
        this.loader.style.cssText = `
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            background: rgba(255, 255, 255, 0.9);
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
            z-index: 1000;
            display: flex;
            align-items: center;
            gap: 10px;
        `;
        
        const spinner = document.createElement('div');
        spinner.style.cssText = `
            width: 20px;
            height: 20px;
            border: 2px solid #f3f3f3;
            border-top: 2px solid #8e1537;
            border-radius: 50%;
            animation: spin 1s linear infinite;
        `;
        
        const text = document.createElement('span');
        text.textContent = 'Loading...';
        text.style.cssText = `
            font-size: 14px;
            color: #2d3748;
        `;
        
        this.loader.appendChild(spinner);
        this.loader.appendChild(text);
        
        const style = document.createElement('style');
        style.textContent = `
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
        `;
        this.loader.appendChild(style);
        
        this.container.appendChild(this.loader);
    }

    hideLoader() {
        if (this.loader) {
            this.loader.remove();
            this.loader = null;
        }
    }

    createVisualization(container) {
        // The full container is needed to find elements inside the shadow root.
        this.wholeContainer = container;
        
        // Selected nodes, keyed by node ID.
        this.sidebarNodes = new Map();
        
        const wrapper = document.createElement('div');
        wrapper.className = 'knowledge-graph-layout';
        wrapper.style.cssText = `
            display: flex;
            width: 100%;
            height: 100%;
            position: relative;
        `;
        container.appendChild(wrapper);

        const graphContainer = document.createElement('div');
        graphContainer.className = 'knowledge-graph-viewport';
        graphContainer.style.cssText = `
            flex: 1;
            position: relative;
            min-width: 0;
            min-height: 0;
            height: 100%;
            overflow: hidden;
        `;
        wrapper.appendChild(graphContainer);

        const sidebar = document.createElement('div');
        sidebar.className = 'sidebar knowledge-graph-sidebar';
        sidebar.style.cssText = `
            width: 250px;
            background: #f7fafc;
            padding: 20px;
            border-left: 1px solid #e2e8f0;
            position: relative;
            height: 100%;
            display: flex;
            flex-direction: column;
        `;
        wrapper.appendChild(sidebar);
        
        const sidebarHeader = document.createElement('div');
        sidebarHeader.className = 'sidebar-header';
        sidebarHeader.style.cssText = `
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 1px solid #e2e8f0;
        `;
        
        const headerTitle = document.createElement('div');
        headerTitle.textContent = 'Selected Components';
        headerTitle.style.cssText = `
            font-weight: bold;
            font-size: 14px;
            color: #2d3748;
            margin-bottom: 8px;
        `;
        
        const explanatoryText = document.createElement('div');
        explanatoryText.textContent = 'Selecting nodes will display here, allowing you to create custom quiz';
        explanatoryText.style.cssText = `
            font-size: 11px;
            color: #718096;
            line-height: 1.4;
            margin-bottom: 8px;
        `;
        
        sidebarHeader.appendChild(headerTitle);
        sidebarHeader.appendChild(explanatoryText);
        sidebar.appendChild(sidebarHeader);
        
        const quizItemsContainer = document.createElement('div');
        quizItemsContainer.className = 'quiz-items-container';
        quizItemsContainer.style.cssText = `
            flex: 1;
            overflow-y: auto;
            margin-bottom: 80px; /* Space for fixed button container */
            max-height: calc(100% - 120px); /* Adjust based on header and button space */
        `;
        sidebar.appendChild(quizItemsContainer);
    
        const buttonContainer = document.createElement('div');
        buttonContainer.className = 'knowledge-graph-actions';
        buttonContainer.style.cssText = `
            position: absolute;
            bottom: 20px;
            left: 20px;
            right: 20px;
            padding-top: 10px;
            border-top: 1px solid #e2e8f0;
            background: #f7fafc;
        `;
    
        const generateButton = document.createElement('button');
        generateButton.id = 'generate-summative-btn';
        generateButton.innerHTML = `
            <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                <polyline points="14 2 14 8 20 8"></polyline>
                <line x1="16" y1="13" x2="8" y2="13"></line>
                <line x1="16" y1="17" x2="8" y2="17"></line>
                <polyline points="10 9 9 9 8 9"></polyline>
            </svg>
            Generate Custom Quiz
        `;
        generateButton.style.cssText = `
            display: flex;
            align-items: center;
            justify-content: center;
            width: 100%;
            padding: 8px 16px;
            background-color: #CBD5E0;
            color: white;
            border: none;
            border-radius: 6px;
            font-size: 14px;
            font-weight: 500;
            cursor: not-allowed;
            transition: background-color 0.2s;
            gap: 8px;
        `;
        generateButton.disabled = true;
        enableTooltip(generateButton, "Select nodes to generate custom quiz", container);
    
        generateButton.addEventListener('mouseover', () => {
            generateButton.style.backgroundColor = '#74132f';
        });
    
        generateButton.addEventListener('mouseout', () => {
            generateButton.style.backgroundColor = '#8e1537';
        });
    
        generateButton.addEventListener('click', async () => {
            
            const sidebar = this.wholeContainer.querySelector('.sidebar');
            if (!sidebar) {
                console.error('Sidebar not found in wholeContainer');
                alert('Sidebar not found. Please try again.');
                return;
            }
            
            const quizItems = sidebar.querySelectorAll('[data-quiz-id]');
            
            if (quizItems.length === 0) {
                console.error('No quiz items found in sidebar');
                alert('No items selected. Please select some nodes and try again.');
                return;
            }
            
            const selectedNodesData = Array.from(quizItems).map(quizItem => {
                const nodeId = quizItem.dataset.quizId;
                const content = quizItem.dataset.content || '';
                const pageUrl = quizItem.dataset.pageUrl || '';
                const domain = quizItem.dataset.domain || '';
                const level = parseInt(quizItem.dataset.level) || 0;
                const position = parseFloat(quizItem.dataset.position) || 0;
                
                const nameElement = quizItem.querySelector('div[style*="font-weight: 500"]');
                const label = nameElement ? nameElement.textContent.trim() : 'Unknown';
                
                return {
                    id: nodeId,
                    label: label,
                    content: content,
                    pageUrl: pageUrl,
                    domain: domain,
                    level: level,
                    position: position
                };
            });

            if (selectedNodesData.length === 0) {
                console.error('No valid selected nodes found');
                alert('No valid nodes selected. Please select some nodes and try again.');
                return;
            }

            const title = selectedNodesData
                .map(node => node.label)
                .join(' | ');

            // Keep each text with its source, for the reference tooltips.
            const contentWithSources = selectedNodesData.map((node, index) => ({
                sourceId: `source-${index}`,
                label: node.label,
                content: node.content || `Section: ${node.label}\nContent: Please visit this section to generate content.`,
                pageUrl: node.pageUrl,
                domain: node.domain,
                level: node.level,
                position: node.position
            }));

            const quizPromptText = contentWithSources
                .map(source => `## ${source.label}\n\n${source.content}`)
                .join('\n\n---\n\n');

            const event = new CustomEvent('aiActionCompleted', {
                detail: {
                    type: "summative",
                    title: title,
                    text: quizPromptText,
                    selectedNodesData: selectedNodesData,
                    contentWithSources: contentWithSources
                },
                bubbles: true,
                composed: true
            });
            container.dispatchEvent(event);

            const modal = container.closest('.modal') || container.parentElement;
            if (modal) {
                modal.style.display = 'none';
            }
        });
    
        buttonContainer.appendChild(generateButton);

        const analyzeButton = document.createElement('button');
        analyzeButton.id = 'analyze-progress-btn';
        analyzeButton.innerHTML = `
            <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"></path>
                <path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"></path>
            </svg>
            Analyze my Progress
        `;
        analyzeButton.style.cssText = `
            display: flex;
            align-items: center;
            justify-content: center;
            width: 100%;
            padding: 8px 16px;
            background-color: #8e1537;
            color: white;
            border: none;
            border-radius: 6px;
            font-size: 14px;
            font-weight: 500;
            cursor: pointer;
            transition: background-color 0.2s;
            gap: 8px;
            margin-top: 8px;
        `;

        analyzeButton.addEventListener('mouseover', () => {
            analyzeButton.style.backgroundColor = '#74132f';
        });

        analyzeButton.addEventListener('mouseout', () => {
            analyzeButton.style.backgroundColor = '#8e1537';
        });

        analyzeButton.addEventListener('click', async () => {
            let progressReport;
            try {
                progressReport = await generateProgressReport();
                
                if (progressReport.success) {
                    
                    if (!progressReport.charts?.xyChart || !progressReport.charts?.quadrantChart) {
                        console.warn('Missing chart data:', {
                            hasXYChart: !!progressReport.charts?.xyChart,
                            hasQuadrantChart: !!progressReport.charts?.quadrantChart
                        });
                    }

                    container.dispatchEvent(new CustomEvent('aiActionCompleted', {
                        bubbles: true,
                        composed: true,
                        detail: {
                            text: progressReport.report,
                            type: "progress_report",
                            xyChart: progressReport.charts?.xyChart || '',
                            quadrantChart: progressReport.charts?.quadrantChart || ''
                        }
                    }));

                }
            } catch (error) {
                console.error('Error generating progress report:', error);
                return;
            }

            const modal = container.closest('.modal') || container.parentElement;
            if (modal) {
                modal.style.display = 'none';
            }
        });

        enableTooltip(analyzeButton, "View your learning progress analysis", container);
        buttonContainer.appendChild(analyzeButton);
        sidebar.appendChild(buttonContainer);

        const containerRect = graphContainer.getBoundingClientRect();
        this.width = containerRect.width;
        this.height = containerRect.height;

        this.graphContainer = graphContainer;
        
        this.addViewToggle(graphContainer);
        
        this.createRadialTree(graphContainer);
        if (window.matchMedia('(max-width: 640px)').matches) this.switchToListView();

        const legend = document.createElement('div');
        legend.style.cssText = `
            background: rgba(255, 255, 255, 0.9);
            padding: 10px 0;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            z-index: 2;
        `;

        const legendTitle = document.createElement('h3');
        legendTitle.textContent = 'Knowledge Graph';
        legendTitle.style.cssText = `
            margin: 0 0 15px 0;
            font-size: 14px;
            color: #2d3748;
        `;
        legend.appendChild(legendTitle);

        const legendItems = [
            { color: '#8e1537', label: 'Pages & Topics (clickable)' },
            { color: '#999', label: 'Sections & Subsections' },
            { color: '#ff6b6b', label: 'Truncated (too many items)' },
            { color: '#ffd700', label: 'Selected for Quiz' },
            { color: '#555', label: 'Tree Connections' }
        ];

        legendItems.forEach(item => {
            const itemDiv = document.createElement('div');
            itemDiv.style.cssText = `
                display: flex;
                align-items: center;
                margin-bottom: 5px;
            `;

            const colorBox = document.createElement('div');
            colorBox.style.cssText = `
                width: 15px;
                height: 15px;
                background: ${item.color};
                margin-right: 8px;
                border-radius: 3px;
            `;

            const label = document.createElement('span');
            label.textContent = item.label;
            label.style.cssText = `
                font-size: 12px;
                color: #4a5568;
            `;

            itemDiv.appendChild(colorBox);
            itemDiv.appendChild(label);
            legend.appendChild(itemDiv);
        });

        const guide = document.createElement('details');
        guide.style.cssText = 'flex: 0 0 auto; margin: 6px 0; max-height: 335px; overflow: auto;';
        const guideSummary = document.createElement('summary');
        guideSummary.textContent = 'Graph legend and guide';
        guideSummary.style.cssText = 'cursor: pointer; font-size: 12px; color: #2d3748;';
        guide.append(guideSummary, legend);
        sidebar.insertBefore(guide, quizItemsContainer);

        const explanation = document.createElement('div');
        explanation.style.cssText = `
            background: rgba(255, 255, 255, 0.9);
            padding: 6px 0 4px 0;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            z-index: 2;
            max-width: 300px;
            font-family: monospace;
            font-size: 11px;
            line-height: 1.3;
        `;

        explanation.innerHTML = `
            <h3 style="margin: 0 0 4px 0; font-size: 12.5px; color: #2d3748;">Radial Knowledge Tree</h3>
            <p style="margin: 0; color: #4a5568;">
                • Center = Root · Branches = Topics<br>
                • Click crimson nodes to expand<br>
                • Click gray nodes to select for quiz
            </p>
        `;

        guide.appendChild(explanation);
    }

    addViewToggle(container) {
        const toggleContainer = document.createElement('div');
        toggleContainer.style.cssText = `
            position: absolute;
            top: 20px;
            right: 20px;
            z-index: 100;
            background: rgba(255, 255, 255, 0.9);
            padding: 8px 12px;
            border-radius: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 12px;
            color: #2d3748;
        `;

        const treeLabel = document.createElement('span');
        treeLabel.textContent = 'Tree';
        treeLabel.style.cssText = `
            color: #8e1537;
            font-weight: bold;
            cursor: pointer;
        `;
        treeLabel.addEventListener('click', () => {
            if (this.currentView !== 'tree') this.switchToTreeView();
        });

        const listLabel = document.createElement('span');
        listLabel.textContent = 'List';
        listLabel.style.cssText = `
            color: #718096;
            cursor: pointer;
        `;
        listLabel.addEventListener('click', () => {
            if (this.currentView !== 'list') this.switchToListView();
        });

        const toggleSwitch = document.createElement('button');
        toggleSwitch.id = 'switch-view';
        toggleSwitch.type = 'button';
        toggleSwitch.className = 'knowledge-graph-view-toggle';
        toggleSwitch.setAttribute('role', 'switch');
        toggleSwitch.setAttribute('aria-label', 'List view');
        toggleSwitch.setAttribute('aria-checked', 'false');
        toggleSwitch.style.cssText = `
            position: relative;
            width: 40px;
            height: 20px;
            background: #8e1537;
            border-radius: 10px;
            cursor: pointer;
            transition: all 0.3s ease;
        `;

        const toggleSlider = document.createElement('div');
        toggleSlider.style.cssText = `
            position: absolute;
            top: 2px;
            left: 2px;
            width: 16px;
            height: 16px;
            background: white;
            border-radius: 50%;
            transition: all 0.3s ease;
            box-shadow: 0 2px 4px rgba(0,0,0,0.2);
        `;

        toggleSwitch.appendChild(toggleSlider);
        toggleContainer.appendChild(treeLabel);
        toggleContainer.appendChild(toggleSwitch);
        toggleContainer.appendChild(listLabel);

        toggleSwitch.addEventListener('click', () => {
            this.toggleView();
        });

        container.appendChild(toggleContainer);
        
        this.toggleContainer = toggleContainer;
        this.toggleSwitch = toggleSwitch;
        this.toggleSlider = toggleSlider;
        this.treeLabel = treeLabel;
        this.listLabel = listLabel;
        this.currentView = 'tree';
    }

    toggleView() {
        if (this.currentView === 'tree') {
            this.switchToListView();
        } else {
            this.switchToTreeView();
        }
    }

    switchToListView() {
        this.currentView = 'list';
        this.toggleSwitch.setAttribute('aria-checked', 'true');
        
        this.toggleSwitch.style.background = '#718096';
        this.toggleSlider.style.left = '22px';
        this.treeLabel.style.color = '#718096';
        this.listLabel.style.color = '#8e1537';
        this.listLabel.style.fontWeight = 'bold';
        this.treeLabel.style.fontWeight = 'normal';
        
        const svg = this.graphContainer ? this.graphContainer.querySelector('svg') : this.container.querySelector('svg');
        if (svg) {
            svg.style.display = 'none';
        }
        
        if (!this.treeData) {
            this.initData().then(() => {
                this.createListView();
            }).catch(error => {
                console.error('Failed to initialize tree data:', error);
            });
        } else {
            this.createListView();
        }
    }

    switchToTreeView() {
        this.currentView = 'tree';
        this.toggleSwitch.setAttribute('aria-checked', 'false');
        
        this.toggleSwitch.style.background = '#8e1537';
        this.toggleSlider.style.left = '2px';
        this.treeLabel.style.color = '#8e1537';
        this.treeLabel.style.fontWeight = 'bold';
        this.listLabel.style.color = '#718096';
        this.listLabel.style.fontWeight = 'normal';
        
        const hostEl = this.graphContainer || this.container;
        const listContainer = hostEl.querySelector('#list-view');
        if (listContainer) {
            listContainer.remove();
        }
        
        const svg = hostEl.querySelector('svg');
        if (svg) {
            svg.style.display = 'block';
        }
        this.buildHierarchicalTreeData(false, false).then(treeData => {
            this.treeData = treeData;
            this.updateRadialTree();
        }).catch(() => {
            this.updateRadialTree();
        });
    }

    isDarkModeActive() {
        return Boolean(
            document.documentElement.classList.contains('quarto-dark') ||
            document.body?.classList.contains('quarto-dark') ||
            this.container?.getRootNode?.()?.host?.classList?.contains('dark-mode') ||
            this.container?.closest?.('.dark, .dark-mode')
        );
    }

    createListView() {
        
        // Ignore calls while a list view is being created.
        if (this.isCreatingListView) {
            return;
        }
        
        this.isCreatingListView = true;
        const hostEl = this.graphContainer || this.container;
        
        const existingList = hostEl.querySelector('#list-view');
        if (existingList) {
            existingList.remove();
        }
        
        const isDark = this.isDarkModeActive();
        const listContainer = document.createElement('div');
        listContainer.id = 'list-view';
        listContainer.style.cssText = `
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: ${isDark ? '#1e293b' : 'white'};
            color: ${isDark ? '#f8fafc' : '#2d3748'};
            overflow-y: auto;
            padding: 20px;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            z-index: 10;
        `;
        
        // Rebuild the tree data, because the list view shows all nodes.
        this.buildHierarchicalTreeData(true, true).then(treeData => {
            this.treeData = treeData;
            this.renderListViewContent(listContainer);
            this.isCreatingListView = false;
        }).catch(error => {
            console.error('Failed to build tree data for list view:', error);
            listContainer.innerHTML = '<div style="text-align: center; margin-top: 50px; color: #e53e3e;">Error loading data</div>';
            this.container.appendChild(listContainer);
            this.isCreatingListView = false;
        });
    }

    renderListViewContent(listContainer) {
        if (!this.treeData) {
            console.error('Tree data not available for list view');
            listContainer.innerHTML = '<div style="text-align: center; margin-top: 50px; color: #718096;">Loading...</div>';
            this.container.appendChild(listContainer);
            return;
        }

        const infoPanel = document.createElement(window.matchMedia('(max-width: 640px)').matches ? 'details' : 'div');
        infoPanel.style.cssText = `
            background: #f7fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 16px;
            margin-bottom: 20px;
            font-family: 'Courier New', monospace;
            font-size: 12px;
            line-height: 1.4;
            color: #2d3748;
        `;
        
        infoPanel.innerHTML = `
            <div style="font-weight: bold; margin-bottom: 8px; color: #560d22;">KNOWLEDGE GRAPH LIST VIEW - ALL NODES</div>
            <div style="margin-bottom: 6px;">• Shows ALL pages and ALL heading levels (H1-H6)</div>
            <div style="margin-bottom: 6px;">• Click pages to expand topics</div>
            <div style="margin-bottom: 6px;">• Click H1 topics to expand sections</div>
            <div style="margin-bottom: 6px;">• Click H2+ sections to select for quiz</div>
            <div style="margin-bottom: 6px;">• Selected items appear in sidebar</div>
            <div style="margin-bottom: 6px;">• Use "Generate Custom Quiz" to create quiz</div>
            
            <div style="margin-top: 12px; margin-bottom: 8px; font-weight: bold; color: #560d22;">ICON LEGEND:</div>
            <div style="display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 8px;">
                <div style="display: flex; align-items: center; gap: 4px;">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"></path><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"></path><path d="M8 2v4"></path><path d="M12 2v4"></path><path d="M16 2v4"></path></svg>
                    <span style="font-size: 10px;">Page</span>
                </div>
                <div style="display: flex; align-items: center; gap: 4px;">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><line x1="9" y1="9" x2="15" y2="9"></line><line x1="9" y1="13" x2="15" y2="13"></line><line x1="9" y1="17" x2="13" y2="17"></line></svg>
                    <span style="font-size: 10px;">H1</span>
                </div>
                <div style="display: flex; align-items: center; gap: 4px;">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line></svg>
                    <span style="font-size: 10px;">H2</span>
                </div>
                <div style="display: flex; align-items: center; gap: 4px;">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 12l2 2 4-4"></path><path d="M21 12c-1 0-3-1-3-3s2-3 3-3 3 1 3 3-2 3-3 3"></path><path d="M3 12c1 0 3-1 3-3s-2-3-3-3-3 1-3 3 2 3 3 3"></path><path d="M12 3c0 1-1 3-3 3s-3-2-3-3 1-3 3-3 3 2 3 3"></path><path d="M12 21c0-1 1-3 3-3s3 2 3 3-1 3-3 3-3-2-3-3"></path></svg>
                    <span style="font-size: 10px;">H3</span>
                </div>
                <div style="display: flex; align-items: center; gap: 4px;">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"></circle><path d="M12 1v6m0 6v6m11-7h-6m-6 0H1"></path></svg>
                    <span style="font-size: 10px;">H4</span>
                </div>
                <div style="display: flex; align-items: center; gap: 4px;">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z"></path></svg>
                    <span style="font-size: 10px;">H5</span>
                </div>
                <div style="display: flex; align-items: center; gap: 4px;">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"></path><polyline points="3.27 6.96 12 12.01 20.73 6.96"></polyline><line x1="12" y1="22.08" x2="12" y2="12"></line></svg>
                    <span style="font-size: 10px;">H6</span>
                </div>
            </div>
            
            <div style="color: #718096; font-size: 11px; margin-top: 8px;">
                Duplicate navigation elements (like "Table of contents") are automatically filtered out
            </div>
        `;
        
        if (infoPanel.tagName === 'DETAILS') {
            const summary = document.createElement('summary');
            summary.textContent = 'List view guide';
            summary.style.cssText = 'cursor: pointer; font-weight: bold;';
            infoPanel.prepend(summary);
        }
        listContainer.appendChild(infoPanel);
        
        const listHeaders = document.createElement('div');
        listHeaders.style.cssText = `
            background: #f8f9fa;
            border: 1px solid #e2e8f0;
            border-radius: 6px;
            padding: 8px 12px;
            margin-bottom: 10px;
            font-size: 11px;
            color: #718096;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        `;
        
        listHeaders.innerHTML = `
            <span>Component</span>
            <span>Last Visited</span>
        `;
        
        listContainer.appendChild(listHeaders);
        
        this.buildHierarchicalList(listContainer, this.treeData);

        if (this.graphContainer) {
            this.graphContainer.appendChild(listContainer);
        } else {
            this.container.appendChild(listContainer);
        }
    }

    buildHierarchicalList(container, data, level = 0) {
        if (!data) {
            return;
        }

        const item = document.createElement('div');
        item.className = 'list-item';
        item.style.cssText = `
            margin-left: ${level * 20}px;
            margin-bottom: 8px;
            padding: 8px 12px;
            border-radius: 6px;
            cursor: pointer;
            transition: background-color 0.2s;
            display: flex;
            align-items: center;
            justify-content: space-between;
        `;
        
        // Links are not shown, but other components can read them from data attributes.
        if (data.pageUrl) {
            item.setAttribute('data-page-url', data.pageUrl);
        }
        if (data.id) {
            item.setAttribute('data-node-id', data.id);
        }
        if (data.domain) {
            item.setAttribute('data-domain', data.domain);
        }
        if (data.pageTitle) {
            item.setAttribute('data-page-title', data.pageTitle);
        }
        
        item.addEventListener('click', () => {
            this.handleListItemClick(data, item);
        });
        
        const isDark = this.isDarkModeActive();
        item.addEventListener('mouseenter', () => {
            item.style.backgroundColor = isDark ? '#334155' : '#f7fafc';
        });
        
        item.addEventListener('mouseleave', () => {
            item.style.backgroundColor = 'transparent';
        });
        
        const leftContent = document.createElement('div');
        leftContent.style.cssText = `
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 6px;
            flex: 1;
            min-width: 0;
        `;

        if (level >= 1 && !data.isTruncated) {
            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.className = 'kg-list-checkbox';
            checkbox.checked = this.selectedNodes.has(data.id);
            checkbox.title = 'Select section for Custom Quiz';
            checkbox.style.cssText = 'width: 15px; height: 15px; cursor: pointer; accent-color: #8e1537; flex-shrink: 0;';
            checkbox.addEventListener('click', (e) => {
                e.stopPropagation();
                this.toggleNodeSelection(data);
                checkbox.checked = this.selectedNodes.has(data.id);
            });
            leftContent.appendChild(checkbox);
        }
        
        const icon = document.createElement('span');
        icon.style.cssText = `
            font-size: 14px;
            display: inline-flex;
            align-items: center;
            flex-shrink: 0;
        `;
        icon.innerHTML = this.getLevelIcon(data.level, level);
        
        const title = document.createElement('span');
        title.textContent = data.name;
        title.style.cssText = `
            font-weight: ${level <= 1 ? 'bold' : 'normal'};
            font-size: ${level === 0 ? '16px' : level === 1 ? '14px' : '12px'};
            color: ${isDark ? '#f8fafc' : '#2d3748'};
        `;
        
        leftContent.appendChild(icon);
        leftContent.appendChild(title);

        if (level >= 1 && !data.isTruncated) {
            const tax = resolveChapterTaxonomy(data.pageUrl || (typeof window !== 'undefined' ? window.location?.href : ''));
            if (tax) {
                const badge = document.createElement('span');
                badge.className = 'kg-taxonomy-badge';
                const subjectsLabel = tax.subjects?.length ? ` · ${tax.subjects.slice(0, 2).join(', ')}` : '';
                badge.textContent = `${tax.primaryGroup} — ${tax.groupTitle}${level <= 2 ? subjectsLabel : ''}`;
                badge.style.cssText = `
                    display: inline-flex;
                    align-items: center;
                    padding: 1px 7px;
                    border-radius: 999px;
                    font-size: 10px;
                    font-weight: 600;
                    background: ${isDark ? '#382830' : '#fbf1f4'};
                    color: ${isDark ? '#E85D75' : '#8e1537'};
                    border: 1px solid ${isDark ? '#60404b' : '#dfd2d8'};
                    white-space: nowrap;
                `;
                leftContent.appendChild(badge);
            }
        }
        
        const rightContent = document.createElement('div');
        rightContent.style.cssText = `
            display: flex;
            align-items: center;
            gap: 8px;
        `;
        
        if (data.pageUrl && data.pageUrl !== '') {
            const visitStr = this.getVisitDate(data.pageUrl);
            if (visitStr && visitStr !== 'Unknown') {
                const visitDate = document.createElement('span');
                visitDate.style.cssText = `
                    font-size: 11px;
                    color: #718096;
                    font-family: 'Courier New', monospace;
                `;
                visitDate.textContent = `Last visited: ${visitStr}`;
                rightContent.appendChild(visitDate);
            }
        }
        
        if (data.children && data.children.length > 0) {
            const expandIcon = document.createElement('span');
            expandIcon.className = 'knowledge-graph-expand-icon';
            expandIcon.style.cssText = `
                font-size: 12px;
                color: #718096;
            `;
            expandIcon.textContent = data.isExpanded ? '▼' : '▶';
            rightContent.appendChild(expandIcon);
        }
        
        item.appendChild(leftContent);
        item.appendChild(rightContent);

        container.appendChild(item);
        
        if (data.children && data.children.length > 0) {
            data.children.forEach(child => {
                const childElement = this.buildHierarchicalList(container, child, level + 1);
                // Hide children until the parent is expanded.
                if (!data.isExpanded && childElement) {
                    childElement.style.display = 'none';
                }
            });
        }
        
        return item;
    }

    getLevelIcon(nodeLevel, hierarchyLevel) {
        // A different icon for each heading level.
        if (hierarchyLevel === 0) {
            return '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"></path><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"></path><path d="M8 2v4"></path><path d="M12 2v4"></path><path d="M16 2v4"></path></svg>'; // Root/Page level - Book with pages
        } else if (nodeLevel === 1) {
            return '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><line x1="9" y1="9" x2="15" y2="9"></line><line x1="9" y1="13" x2="15" y2="13"></line><line x1="9" y1="17" x2="13" y2="17"></line></svg>'; // H1 - Document with lines
        } else if (nodeLevel === 2) {
            return '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line></svg>'; // H2 - File with content
        } else if (nodeLevel === 3) {
            return '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 12l2 2 4-4"></path><path d="M21 12c-1 0-3-1-3-3s2-3 3-3 3 1 3 3-2 3-3 3"></path><path d="M3 12c1 0 3-1 3-3s-2-3-3-3-3 1-3 3 2 3 3 3"></path><path d="M12 3c0 1-1 3-3 3s-3-2-3-3 1-3 3-3 3 2 3 3"></path><path d="M12 21c0-1 1-3 3-3s3 2 3 3-1 3-3 3-3-2-3-3"></path></svg>'; // H3 - Network/Connection nodes
        } else if (nodeLevel === 4) {
            return '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"></circle><path d="M12 1v6m0 6v6m11-7h-6m-6 0H1"></path></svg>'; // H4 - Target/Crosshair
        } else if (nodeLevel === 5) {
            return '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z"></path></svg>'; // H5 - Star
        } else if (nodeLevel === 6) {
            return '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"></path><polyline points="3.27 6.96 12 12.01 20.73 6.96"></polyline><line x1="12" y1="22.08" x2="12" y2="12"></line></svg>'; // H6 - Cube/3D shape
        } else {
            return '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line></svg>'; // Default - File with content
        }
    }

    getVisitDate(pageUrl) {
        // The date comes from the visit_ key in localStorage.
        try {
            const visitData = localStorage.getItem(`visit_${pageUrl}`);
            if (visitData) {
                const data = JSON.parse(visitData);
                return data.date || 'Unknown';
            }
        } catch (error) {
        }
        
        // An absent visit receipt does not establish a visit date.
        return 'Unknown';
    }

    handleListItemClick(data, element) {
        if (data.isTruncated && data.id === 'truncated-pages') {
            // "... X more pages" loads all pages.
            this.buildHierarchicalTreeData(true, true);
            const listContainer = this.container.querySelector('#list-view');
            listContainer.innerHTML = '';
            this.createListView();
            return;
        }
        
        if (data.children && data.children.length > 0) {
            data.isExpanded = !data.isExpanded;
            
            const icon = element.querySelector('.knowledge-graph-expand-icon');
            if (icon) icon.textContent = data.isExpanded ? '▼' : '▶';
            
            // Show or hide the children without rebuilding the list.
            this.toggleChildrenVisibility(element, data);
        } else {
            // A leaf is added to the quiz selection.
            this.toggleNodeSelection(data);
        }
    }

    toggleChildrenVisibility(element, data) {
        // The list is flat. An item's children are the rows after it that have a larger
        // left margin.
        let nextElement = element.nextElementSibling;
        const childrenElements = [];
        
        const currentMarginLeft = parseInt(element.style.marginLeft) || 0;
        
        while (nextElement && nextElement.classList && nextElement.classList.contains('list-item')) {
            const nextMarginLeft = parseInt(nextElement.style.marginLeft) || 0;
            
            if (nextMarginLeft > currentMarginLeft) {
                childrenElements.push(nextElement);
                nextElement = nextElement.nextElementSibling;
            } else {
                break;
            }
        }
        
        childrenElements.forEach(childElement => {
            if (data.isExpanded) {
                childElement.style.display = 'flex';
            } else {
                childElement.style.display = 'none';
            }
        });
    }

    createRadialTree(container) {
        const width = Math.min(this.width, this.height);
        const height = width;
        const cx = width * 0.5;
        const cy = height * 0.5;

        const svg = d3.select(container)
            .append('svg')
            .attr('width', width)
            .attr('height', height)
            .attr('viewBox', [-cx, -cy, width, height])
            .attr('style', 'display: block; width: 100%; height: 100%; font: 12px sans-serif;');

        // The title sits at the top left, away from the center of the tree.
        const isDark = this.isDarkModeActive();
        const watermarkGroup = svg.append('g')
            .attr('class', 'knowledge-graph-watermark')
            .attr('transform', `translate(${-cx}, ${-cy})`);
        watermarkGroup.append('text')
            .attr('x', 24)
            .attr('y', 32)
            .attr('text-anchor', 'start')
            .style('font-size', '16px')
            .style('font-weight', '600')
            .style('fill', isDark ? '#cbd5e1' : '#4a5568')
            .style('pointer-events', 'none')
            .text('Knowledge Graph');

        const g = svg.append('g');
        
        const zoom = d3.zoom()
            .scaleExtent([0.5, 3])
            .on('zoom', (event) => {
                g.attr('transform', event.transform);
            });

        svg.call(zoom);

        this.svg = svg;
        this.container = container;
        this.g = g;

        this.updateRadialTree();
    }

    updateRadialTree() {
        if (!this.treeData) return;

        const root = d3.tree()
            .size([2 * Math.PI, Math.min(this.width, this.height) / 2 - 115])
            .separation((a, b) => {
                if (a.parent == b.parent) {
                    return 0.5 / Math.max(a.depth, 1);
                }
                return 1 / Math.max(a.depth, 1);
            })
            (d3.hierarchy(this.treeData)
                .sort((a, b) => d3.ascending(a.data.name, b.data.name)));

        this.g.selectAll('*').remove();
        const isDark = this.isDarkModeActive();

        this.g.append('g')
            .attr('fill', 'none')
            .attr('stroke', isDark ? '#94a3b8' : '#555')
            .attr('stroke-opacity', isDark ? 0.55 : 0.4)
            .attr('stroke-width', 1.5)
            .selectAll('path')
            .data(root.links())
            .join('path')
            .attr('d', d3.linkRadial()
                .angle(d => d.x)
                .radius(d => d.y));

        const nodes = this.g.append('g')
            .selectAll('g')
            .data(root.descendants())
            .join('g')
            .attr('transform', d => `rotate(${d.x * 180 / Math.PI - 90}) translate(${d.y},0)`);

        nodes.append('circle')
            .attr('fill', d => this.getNodeColor(d))
            .attr('stroke', d => {
                if (this.selectedNodes.has(d.data.id)) {
                    return '#8e1537';
                } else if (d.data.isTruncated) {
                    return '#e53e3e';
                } else if (d.children) {
                    return '#560d22';
                }
                return 'none';
            })
            .attr('stroke-width', d => {
                if (this.selectedNodes.has(d.data.id)) {
                    return 3;
                } else if (d.data.isTruncated) {
                    return 2;
                } else if (d.children) {
                    return 2;
                }
                return 0;
            })
            .attr('r', d => {
                if (d.depth === 0) return 8;
                if (d.depth === 1) return 6;
                if (d.depth === 2) return 4;
                return 3;
            })
            .style('cursor', d => d.data.isTruncated ? 'not-allowed' : 'pointer')
            .on('mouseover', (event, d) => {
                this.showNodeTooltip(event, d);
            })
            .on('mouseout', (event, d) => {
                this.hideNodeTooltip();
            })
            .on('click', (event, d) => {
                this.handleRadialNodeClick(event, d);
            });

        // Labels of inner nodes stay horizontal. Alternating their height by depth keeps
        // labels on one line of the tree from overlapping.
        nodes.append('text')
            .attr('dy', d => {
                if (d.children) {
                    if (d.depth === 0) return '1.65em';
                    return d.depth % 2 === 1 ? '-1.15em' : '1.4em';
                }
                return '0.31em';
            })
            .attr('x', d => {
                if (d.children) return 0;
                return d.x < Math.PI ? 8 : -8;
            })
            .attr('text-anchor', d => {
                if (d.children) return 'middle';
                return d.x < Math.PI ? 'start' : 'end';
            })
            .attr('transform', d => {
                if (d.children) {
                    return `rotate(${90 - d.x * 180 / Math.PI})`;
                }
                return d.x >= Math.PI ? 'rotate(180)' : null;
            })
            .attr('paint-order', 'stroke')
            .attr('stroke', isDark ? '#0f172a' : 'white')
            .attr('stroke-width', 3.5)
            .attr('fill', isDark ? '#f8fafc' : '#1e293b')
            .style('font-size', d => {
                if (d.depth === 0) return '13px';
                if (d.depth === 1) return '12px';
                return '10.5px';
            })
            .style('font-weight', d => d.depth <= 2 ? 'bold' : 'normal')
            .style('cursor', d => d.data.isTruncated ? 'not-allowed' : 'pointer')
            .on('click', (event, d) => {
                this.handleRadialNodeClick(event, d);
            })
            .text(d => {
                if (d.depth === 0) return '';
                if (d.depth === 1 && d.children?.length === 1 && /^(Introduction to )?Machine Learning Systems/i.test(String(d.data.name || ''))) {
                    const tax = resolveChapterTaxonomy(d.data.pageUrl || (typeof window !== 'undefined' ? window.location?.href : ''));
                    return tax ? `Vol · ${tax.primaryGroup} (${tax.groupTitle})` : 'Current Volume';
                }
                const maxLength = d.depth === 1 ? 18 : 24;
                return d.data.name.length > maxLength ? 
                    d.data.name.substring(0, maxLength) + '...' : 
                    d.data.name;
            });
    }

    showNodeTooltip(event, d) {
        this.hideNodeTooltip();
        
        const tooltip = document.createElement('div');
        tooltip.id = 'node-tooltip';
        tooltip.style.cssText = `
            position: absolute;
            background: rgba(0, 0, 0, 0.9);
            color: white;
            padding: 12px;
            border-radius: 8px;
            font-size: 12px;
            max-width: 300px;
            z-index: 1000;
            pointer-events: none;
            box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        `;
        
        let content = `<div style="font-weight: bold; margin-bottom: 8px; color: #8e1537;">${escapeSidebarText(d.data.name)}</div>`;
        const tax = resolveChapterTaxonomy(d.data.pageUrl || d.data.url || '');
        const isTaxBadge = /^[FSPQT](?:\s*·|$)/.test(String(d.data.domain || '').trim());
        const taxLabel = isTaxBadge
            ? d.data.domain
            : (tax ? `${tax.primaryGroup} · ${tax.subjects.slice(0, 3).join(', ')}` : '');
        
        if (d.data.isTruncated) {
            content += `<div style="color: #ff6b6b; font-style: italic;">Truncated content</div>`;
        } else if (d.children && d.children.length > 0) {
            if (taxLabel) {
                content += `<div style="margin-bottom: 6px; color: #cbd5e0;">Taxonomy: ${escapeSidebarText(taxLabel)}</div>`;
            }
            content += `<div style="margin-bottom: 6px; color: #cbd5e0;">Children (${d.children.length}):</div>`;
            d.children.forEach(child => {
                const childName = child.data.name.length > 25 ? 
                    child.data.name.substring(0, 25) + '...' : 
                    child.data.name;
                content += `<div style="margin-left: 12px; margin-bottom: 2px;">• ${escapeSidebarText(childName)}</div>`;
            });
        } else if (d.data.pageTitle) {
            content += `<div style="color: #cbd5e0;">Page: ${escapeSidebarText(d.data.pageTitle)}</div>`;
            if (taxLabel) {
                content += `<div style="color: #cbd5e0;">Taxonomy: ${escapeSidebarText(taxLabel)}</div>`;
            } else if (d.data.domain && !/^(127\.0\.0\.1|localhost)$/i.test(String(d.data.domain).trim())) {
                content += `<div style="color: #cbd5e0;">Domain: ${escapeSidebarText(d.data.domain)}</div>`;
            }
        }
        
        tooltip.innerHTML = content;
        
        const rect = this.container.getBoundingClientRect();
        tooltip.style.left = (event.pageX - rect.left + 10) + 'px';
        tooltip.style.top = (event.pageY - rect.top - 10) + 'px';
        
        this.container.appendChild(tooltip);
    }

    hideNodeTooltip() {
        const tooltip = this.container.querySelector('#node-tooltip');
        if (tooltip) {
            tooltip.remove();
        }
    }

    handleRadialNodeClick(event, d) {
        event.stopPropagation();

        // "... more" nodes do not respond to clicks.
        if (d.data.isTruncated) {
            return;
        }

        if (d.children) {
            if (d.data.isExpanded) {
                d.data.isExpanded = false;
                d.children = null;
            } else {
                this.expandNodeWithMoreChildren(d);
            }
            this.updateRadialTree();
        } else {
            this.toggleNodeSelection(d.data);
        }
    }

    async expandNodeWithMoreChildren(node) {
        // A page loads more H1 topics.
        if (node.data.level === 0 && node.data.pageUrl) {
            await this.loadMoreChildrenForPage(node);
        }
        // An H1 loads more H2 sections.
        else if (node.data.level === 1) {
            await this.loadMoreChildrenForTopic(node);
        }
        
        node.data.isExpanded = true;
    }

    async loadMoreChildrenForPage(pageNode) {
        const allTOCEntries = await getAllChapterMapEntries();
        const pageEntry = allTOCEntries.find(entry => entry.url === pageNode.data.pageUrl);
        
        if (pageEntry) {
            // The first five topics are already in the tree.
            const h1Topics = pageEntry.tocData.filter(heading => heading.level === 1);
            const additionalTopics = h1Topics.slice(5);
            
            additionalTopics.forEach(heading => {
                const topicNode = {
                    name: heading.text,
                    children: [],
                    level: heading.level,
                    id: `${pageNode.data.pageUrl}#${heading.id}`,
                    pageUrl: pageNode.data.pageUrl,
                    pageTitle: pageNode.data.pageTitle,
                    domain: pageNode.data.domain,
                    position: heading.position,
                    isExpanded: false,
                    isTruncated: false,
                    content: heading.content || ''
                };
                
                const h2Sections = pageEntry.tocData.filter(h => 
                    h.level === 2 && h.position > heading.position && 
                    h.position < this.findNextH1Position(pageEntry.tocData, heading.position)
                );
                
                h2Sections.slice(0, 5).forEach(section => {
                    topicNode.children.push({
                        name: section.text,
                        children: [],
                        level: section.level,
                        id: `${pageNode.data.pageUrl}#${section.id}`,
                        pageUrl: pageNode.data.pageUrl,
                        pageTitle: pageNode.data.pageTitle,
                        domain: pageNode.data.domain,
                        position: section.position,
                        isExpanded: false,
                        isTruncated: false,
                        content: section.content || ''
                    });
                });
                
                pageNode.children.push(topicNode);
            });
        }
    }

    async loadMoreChildrenForTopic(topicNode) {
        const allTOCEntries = await getAllChapterMapEntries();
        const pageEntry = allTOCEntries.find(entry => entry.url === topicNode.data.pageUrl);
        
        if (pageEntry) {
            // The first five sections are already in the tree.
            const h2Sections = pageEntry.tocData.filter(h => 
                h.level === 2 && h.position > topicNode.data.position && 
                h.position < this.findNextH1Position(pageEntry.tocData, topicNode.data.position)
            );
            
            const additionalSections = h2Sections.slice(5);
            
            additionalSections.forEach(section => {
                topicNode.children.push({
                    name: section.text,
                    children: [],
                    level: section.level,
                    id: `${topicNode.data.pageUrl}#${section.id}`,
                    pageUrl: topicNode.data.pageUrl,
                    pageTitle: topicNode.data.pageTitle,
                    domain: topicNode.data.domain,
                    position: section.position,
                    isExpanded: false,
                    isTruncated: false,
                    content: section.content || ''
                });
            });
        }
    }

    findNextH1Position(tocData, currentPosition) {
        const nextH1 = tocData.find(h => h.level === 1 && h.position > currentPosition);
        return nextH1 ? nextH1.position : Infinity;
    }

    // handleNodeClick, expandNode, collapseNode, updateGraphVisualization and the
    // drag handlers belong to a force layout. Nothing in this file creates its
    // simulation, and the radial tree has its own click handler.
    handleNodeClick(event, d) {
        if (d.hasChildren && !d.isExpanded) {
            this.expandNode(d);
        } else if (d.isExpanded) {
            this.collapseNode(d);
        } else {
            this.toggleNodeSelection(d);
        }
    }

    expandNode(node) {
        
        this.showLoader();
        
        const childNodes = this.allTOCData.filter(child => 
            child.pageUrl === node.pageUrl && 
            child.level === node.level + 1 &&
            child.position > node.position &&
            child.position < this.findNextSiblingPosition(node)
        );
        
        if (childNodes.length > 0) {
            this.positionChildNodesAroundParent(node, childNodes);
            
            this.nodes.push(...childNodes);
            
            const newLinks = childNodes.map(child => ({
                source: node.id,
                target: child.id,
                type: 'hierarchical',
                level: child.level,
                weight: 2,
                color: '#8e1537'
            }));
            
            this.links.push(...newLinks);
            
            node.isExpanded = true;
            
            this.updateGraphVisualization();
            
        }
        
        setTimeout(() => this.hideLoader(), 300);
    }

    positionChildNodesAroundParent(parentNode, childNodes) {
        const parentX = parentNode.x;
        const parentY = parentNode.y;
        const childCount = childNodes.length;
        
        if (childCount === 0) return;
        
        const radius = Math.max(150, childCount * 30);
        
        childNodes.forEach((child, index) => {
            const angle = (2 * Math.PI * index) / childCount;
            const childX = parentX + radius * Math.cos(angle);
            const childY = parentY + radius * Math.sin(angle);
            
            // Small random offsets avoid a perfect circle.
            const randomOffset = 20;
            child.x = childX + (Math.random() - 0.5) * randomOffset;
            child.y = childY + (Math.random() - 0.5) * randomOffset;
            
        });
    }

    collapseNode(node) {
        
        const childNodes = this.nodes.filter(n => 
            n.pageUrl === node.pageUrl && 
            n.level > node.level &&
            n.position > node.position &&
            n.position < this.findNextSiblingPosition(node)
        );
        
        if (childNodes.length > 0) {
            this.nodes = this.nodes.filter(n => !childNodes.includes(n));
            
            this.links = this.links.filter(link => {
                const sourceId = link.source.id || link.source;
                const targetId = link.target.id || link.target;
                return !childNodes.some(child => child.id === sourceId || child.id === targetId);
            });
            
            node.isExpanded = false;
            
            this.updateGraphVisualization();
            
        }
    }

    findNextSiblingPosition(node) {
        const siblings = this.allTOCData.filter(n => 
            n.pageUrl === node.pageUrl && 
            n.level === node.level &&
            n.position > node.position
        );
        
        if (siblings.length > 0) {
            return Math.min(...siblings.map(s => s.position));
        }
        
        return Infinity;
    }

    toggleNodeSelection(node) {
        const sidebar = this.wholeContainer?.querySelector('.quiz-items-container') || this.wholeContainer?.querySelector('.sidebar') || this.container.querySelector('.sidebar') || this.container;
        if (this.selectedNodes.has(node.id)) {
            this.selectedNodes.delete(node.id);
            
            const listItems = sidebar.querySelectorAll(`[data-id="${CSS.escape(String(node.id))}"], [data-quiz-id="${CSS.escape(String(node.id))}"]`);
            listItems.forEach((listItem) => {
                listItem.style.opacity = '0';
                setTimeout(() => listItem.remove(), 300);
            });
        } else {
            this.selectedNodes.add(node.id);
            this.showNodeDetails(node);
        }
        
        const generateButton = this.wholeContainer.querySelector('#generate-summative-btn');
        if (generateButton) {
            const hasSelectedNodes = this.selectedNodes.size > 0;
            generateButton.disabled = !hasSelectedNodes;
            generateButton.style.backgroundColor = hasSelectedNodes ? '#8e1537' : '#CBD5E0';
            generateButton.style.cursor = hasSelectedNodes ? 'pointer' : 'not-allowed';
        }
        
        localStorage.setItem('knowledgeGraphSelectedNodes', 
            JSON.stringify(Array.from(this.selectedNodes)));
    }

    showNodeDetails(node) {
        // The sidebar is the only place that shows the selection.
        this.selectNodeForQuiz(node);
    }

    selectNodeForQuiz(node) {
        
        if (!this.selectedNodes.has(node.id)) {
            this.selectedNodes.add(node.id);
        }
        
        // Adds the node to the quiz selection list. The quiz button reads the content and
        // source back from the data attributes set here.
        const sidebar = this.wholeContainer.querySelector('.sidebar');
        
        const existingItem = sidebar.querySelector(`[data-quiz-id="${CSS.escape(String(node.id))}"]`);
        if (existingItem) {
            return;
        }
        
        const quizItem = document.createElement('div');
        quizItem.dataset.quizId = node.id;
        quizItem.dataset.content = node.content || '';
        quizItem.dataset.pageUrl = node.pageUrl || '';
        quizItem.dataset.domain = node.domain || '';
        quizItem.dataset.level = node.level || 0;
        quizItem.dataset.position = node.position || 0;
        quizItem.style.cssText = `
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 8px 12px;
            margin: 5px 0;
            background: #fcf4f6;
            border: 1px solid #dfaab8;
            border-radius: 6px;
            font-size: 12px;
            color: #2d3748;
        `;
        
        const pageUrl = node.pageUrl || node.url || '';
        const domain = node.domain || '';
        const tax = resolveChapterTaxonomy(pageUrl);
        const isTaxBadge = /^[FSPQT](?:\s*·|$)/.test(String(domain).trim());
        const taxLabel = isTaxBadge
            ? domain
            : (tax ? `${tax.primaryGroup} · ${tax.subjects.slice(0, 3).join(', ')}` : '');
        const subtitleDisplay = taxLabel
            ? `Taxonomy: ${escapeSidebarText(taxLabel)}`
            : (/^(127\.0\.0\.1|localhost)$/i.test(String(domain).trim()) ? '' : escapeSidebarText(domain));
        const rawVisitDate = this.getVisitDate(pageUrl);
        const visitDate = rawVisitDate && rawVisitDate !== 'Unknown' ? rawVisitDate : 'Chapter Section';

        quizItem.innerHTML = `
            <div style="flex: 1; margin-right: 8px;">
                <div style="font-weight: 500; margin-bottom: 2px;">${escapeSidebarText(node.name || node.label)}</div>
                <div style="font-size: 10px; color: #718096; margin-bottom: 1px;">${subtitleDisplay}</div>
                <div style="font-size: 9px; color: #a0aec0;">${escapeSidebarText(visitDate)}</div>
            </div>
            <button class="remove-quiz-item" style="
                background: #e53e3e;
                color: white;
                border: none;
                border-radius: 3px;
                width: 20px;
                height: 20px;
                cursor: pointer;
                font-size: 12px;
                display: flex;
                align-items: center;
                justify-content: center;
            ">×</button>
        `;

        const removeBtn = quizItem.querySelector('.remove-quiz-item');
        removeBtn.addEventListener('click', () => {
            this.selectedNodes.delete(node.id);
            quizItem.remove();

            const generateButton = this.wholeContainer.querySelector('#generate-summative-btn');
            if (generateButton) {
                const hasSelectedNodes = this.selectedNodes.size > 0;
                generateButton.disabled = !hasSelectedNodes;
                generateButton.style.backgroundColor = hasSelectedNodes ? '#8e1537' : '#CBD5E0';
                generateButton.style.cursor = hasSelectedNodes ? 'pointer' : 'not-allowed';
            }
        });
        
        const quizItemsContainer = sidebar.querySelector('.quiz-items-container');
        
        if (quizItemsContainer) {
            quizItemsContainer.appendChild(quizItem);
        } else {
            // Without the scroll area, insert above the buttons.
            const buttonContainer = sidebar.querySelector('div[style*="position: absolute; bottom"]');
            if (buttonContainer) {
                sidebar.insertBefore(quizItem, buttonContainer);
            } else {
                sidebar.appendChild(quizItem);
            }
        }
        
        const generateButton = this.wholeContainer.querySelector('#generate-summative-btn');
        if (generateButton) {
            const hasSelectedNodes = this.selectedNodes.size > 0;
            generateButton.disabled = !hasSelectedNodes;
            generateButton.style.backgroundColor = hasSelectedNodes ? '#8e1537' : '#CBD5E0';
            generateButton.style.cursor = hasSelectedNodes ? 'pointer' : 'not-allowed';
        }
        
        localStorage.setItem('knowledgeGraphSelectedNodes', 
            JSON.stringify(Array.from(this.selectedNodes)));
    }

    updateGraphVisualization() {
        this.simulation.nodes(this.nodes);
        this.simulation.force('link').links(this.links);
        
        this.updateNodesAndLinks();
        
        const nodeCount = this.nodes.length;
        if (nodeCount > 20) {
            // Weaker forces keep a large graph stable.
            this.simulation.force('charge').strength(-1500);
            this.simulation.force('collision').radius(d => d.size + 60);
        } else {
            // Stronger forces spread out a small graph.
            this.simulation.force('charge').strength(-3000);
            this.simulation.force('collision').radius(d => d.size + 80);
        }
        
        this.simulation.alpha(0.5).restart();
    }

    updateNodesAndLinks() {
        this.linkGroup.selectAll('line')
            .data(this.links, d => `${d.source.id || d.source}-${d.target.id || d.target}`)
            .join(
                enter => enter.append('line')
                    .attr('class', 'link')
                    .attr('stroke-width', d => Math.max(2, d.weight * 2))
                    .attr('stroke', d => d.color || '#2d3748')
                    .attr('stroke-opacity', 0.8),
                update => update,
                exit => exit.remove()
            );
        
        const nodeUpdate = this.nodeGroup.selectAll('g')
            .data(this.nodes, d => d.id);
        
        const nodeEnter = nodeUpdate.enter()
            .append('g')
            .each(function(d, i, nodes) {
                if (d.x === null || d.y === null) {
                    const width = this.parentNode.parentNode.clientWidth || 1200;
                    const height = this.parentNode.parentNode.clientHeight || 800;
                    // Lay out nodes without a position in a grid.
                    const totalNodes = nodes.length;
                    const cols = Math.ceil(Math.sqrt(totalNodes));
                    const rows = Math.ceil(totalNodes / cols);
                    const colWidth = width / (cols + 1);
                    const rowHeight = height / (rows + 1);
                    
                    const col = i % cols;
                    const row = Math.floor(i / cols);
                    
                    d.x = (col + 1) * colWidth + (Math.random() - 0.5) * colWidth * 0.2;
                    d.y = (row + 1) * rowHeight + (Math.random() - 0.5) * rowHeight * 0.2;
                }
            });
        
        nodeEnter.append('circle')
            .attr('r', d => d.size)
            .attr('fill', d => {
                if (this.selectedNodes.has(d.id)) {
                    return this.colors.selected;
                }
                return d.color;
            })
            .attr('stroke', d => {
                if (this.selectedNodes.has(d.id)) {
                    return '#ffd700';
                } else if (d.hasChildren && !d.isExpanded) {
                    return '#8e1537';
                } else if (d.isExpanded) {
                    return '#560d22';
                }
                return 'none';
            })
            .attr('stroke-width', d => {
                if (this.selectedNodes.has(d.id)) {
                    return 3;
                } else if (d.hasChildren) {
                    return 2;
                }
                return 0;
            })
            .style('opacity', d => d.opacity)
            .on('click', (event, d) => {
                this.handleNodeClick(event, d);
            });
        
        nodeEnter.append('text')
            .text(d => d.label)
            .attr('x', 15)
            .attr('y', 5)
            .style('font-size', '12px')
            .style('fill', '#2d3748');
        
        nodeUpdate.exit().remove();
        
        this.nodeLabelGroup.selectAll('text')
            .data(this.nodes, d => d.id)
            .join(
                enter => enter.append('text')
                    .attr('class', 'node-label')
                    .text(d => d.label)
                    .attr('font-size', d => Math.max(10, d.size * 0.4))
                    .attr('font-weight', d => d.level === 1 ? 'bold' : 'normal')
                    .attr('text-anchor', 'middle')
                    .attr('dy', d => d.size + 15)
                    .style('pointer-events', 'none')
                    .style('fill', '#2d3748'),
                update => update,
                exit => exit.remove()
            );
    }

    fitToView() {
        if (!this.svg || !this.nodes || !this.nodes.length) return;
        
        const nodesWithPositions = this.nodes.filter(node => 
            node.x !== null && node.y !== null && 
            !isNaN(node.x) && !isNaN(node.y)
        );
        
        if (nodesWithPositions.length === 0) {
            // No node has a position yet, so try again later.
            setTimeout(() => this.fitToView(), 500);
            return;
        }
        
        const bounds = nodesWithPositions.reduce((acc, node) => {
            acc.minX = Math.min(acc.minX, node.x);
            acc.maxX = Math.max(acc.maxX, node.x);
            acc.minY = Math.min(acc.minY, node.y);
            acc.maxY = Math.max(acc.maxY, node.y);
            return acc;
        }, { minX: Infinity, maxX: -Infinity, minY: Infinity, maxY: -Infinity });
        
        if (bounds.minX === Infinity) return;
        
        const padding = 100;
        const width = bounds.maxX - bounds.minX + padding * 2;
        const height = bounds.maxY - bounds.minY + padding * 2;
        
        const scaleX = this.width / width;
        const scaleY = this.height / height;
        const scale = Math.min(scaleX, scaleY, 1); // Never enlarge
        
        const centerX = (bounds.minX + bounds.maxX) / 2;
        const centerY = (bounds.minY + bounds.maxY) / 2;
        
        const translateX = this.width / 2 - centerX * scale;
        const translateY = this.height / 2 - centerY * scale;
        
        const transform = d3.zoomIdentity
            .translate(translateX, translateY)
            .scale(scale);
        
        this.svg.transition()
            .duration(1000)
            .call(d3.zoom().transform, transform);
    }

    dragstarted(event, d) {
        if (!event.active) this.simulation.alphaTarget(0.3).restart();
        d.fx = d.x;
        d.fy = d.y;
    }

    dragged(event, d) {
        d.fx = event.x;
        d.fy = event.y;
    }

    dragended(event, d) {
        if (!event.active) this.simulation.alphaTarget(0);
        d.fx = null;
        d.fy = null;
    }

}

function createLoadingSpinner() {
    const spinner = document.createElement('div');
    spinner.id = 'knowledge-graph-spinner';
    spinner.style.cssText = `
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        width: 50px;
        height: 50px;
        border: 5px solid #f3f3f3;
        border-top: 5px solid #3498db;
        border-radius: 50%;
        animation: spin 1s linear infinite;
    `;

    const style = document.createElement('style');
    style.textContent = `
        @keyframes spin {
            0% { transform: translate(-50%, -50%) rotate(0deg); }
            100% { transform: translate(-50%, -50%) rotate(360deg); }
        }
    `;
    spinner.appendChild(style);
    return spinner;
}
export function showKnowledgeGraph(shadowRoot) {
    if (!modalInstance) {
        const modal = document.createElement('div');
        modal.id = 'socratiq-knowledge-graph-modal';
        modal.style.cssText = `
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0,0,0,0.8);
            display: flex;
            justify-content: center;
            align-items: center;
            z-index: 1000;
        `;

        const content = document.createElement('div');
        content.style.cssText = `
            background: white;
            padding: 20px;
            border-radius: 10px;
            width: 90%;
            height: 90%;
            position: relative;
            display: flex;
            flex-direction: column;
        `;

        const closeKnowledgeGraphModal = () => {
            modal.style.display = 'none';
            document.removeEventListener('keydown', handleEscape);
        };

        modal.addEventListener('click', (e) => {
            if (e.target === modal) {
                closeKnowledgeGraphModal();
            }
        });

        const handleEscape = (e) => {
            if (e.key === 'Escape') {
                closeKnowledgeGraphModal();
            }
        };

        // Remove the key listener once the window is hidden.
        const observer = new MutationObserver((mutations) => {
            mutations.forEach((mutation) => {
                if (mutation.type === 'attributes' && mutation.attributeName === 'style') {
                    if (modal.style.display === 'none') {
                        document.removeEventListener('keydown', handleEscape);
                    }
                }
            });
        });
        observer.observe(modal, { attributes: true });

        const closeButton = document.createElement('button');
        closeButton.textContent = '×';
        closeButton.setAttribute('aria-label', 'Close knowledge graph');
        closeButton.style.cssText = `
            position: absolute;
            top: 10px;
            right: 10px;
            width: 40px;
            height: 40px;
            min-width: 40px;
            min-height: 40px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 9999px;
            border: none;
            background: none;
            font-size: 24px;
            cursor: pointer;
            z-index: 20;
        `;

        content.appendChild(closeButton);
        modal.appendChild(content);
        shadowRoot.appendChild(modal);

        closeButton.onclick = () => {
            closeKnowledgeGraphModal();
        };

        modalInstance = { modal, content, handleEscape, closeKnowledgeGraphModal };
    }

    const { modal, content, handleEscape } = modalInstance;
    
    const closeButton = content.firstChild;
    content.innerHTML = '';
    content.appendChild(closeButton);

    modal.style.display = 'flex';
    document.removeEventListener('keydown', handleEscape);
    document.addEventListener('keydown', handleEscape);
    closeButton.focus({preventScroll: true});
    const spinner = createLoadingSpinner();
    content.appendChild(spinner);

    const graph = new KnowledgeGraph();
    
    graph.initData().then(() => {
        if (spinner && spinner.parentNode === content) {
            content.removeChild(spinner);
        }
        graph.createVisualization(content);
    }).catch(error => {
        console.error('Error creating knowledge graph:', error);
        if (spinner && spinner.parentNode === content) {
            content.removeChild(spinner);
        }
        
        const errorMsg = document.createElement('div');
        errorMsg.style.cssText = `
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            color: red;
            text-align: center;
        `;
        errorMsg.textContent = 'Error loading knowledge graph. Please try again.';
        content.appendChild(errorMsg);
        
        setTimeout(() => {
            if (errorMsg && errorMsg.parentNode === content) {
                content.removeChild(errorMsg);
            }
        }, 3000);
    });
}

export function initKnowledgeGraph(shadowRoot) {
    const knowledgeGraphBtn = shadowRoot.querySelector('#knowledge-graph-btn');
    enableTooltip(knowledgeGraphBtn, "View the knowledge graph", shadowRoot);
    knowledgeGraphBtn.addEventListener('click', () => {
        showKnowledgeGraph(shadowRoot);
    });
}
