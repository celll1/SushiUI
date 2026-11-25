"use client";

import { useState, useRef, useEffect, KeyboardEvent, ChangeEvent, TextareaHTMLAttributes, forwardRef, useImperativeHandle } from "react";
import Textarea from "./Textarea";
import TagSuggestions from "./TagSuggestions";
import {
  searchTags,
  getCurrentTag,
  replaceCurrentTag,
  deleteTagAtCursor,
  swapTagWithAdjacent,
  jumpToNextDelimiter,
  jumpToPreviousDelimiter,
  addToRecentTags,
  removeFromRecentTags,
  TagFilterMode,
  getNextFilterMode,
  getPreviousFilterMode,
  getPromptTagKeys,
  normalizeTagForMatching,
} from "@/utils/tagSuggestions";
import { readH3PromptEditingMode } from "@/utils/h3PromptAssist";
import type { H3PromptEditingMode } from "@/utils/h3PromptAssist";

interface TagSuggestion {
  tag: string;
  count: number;
  category: string;
}

interface TextareaWithTagSuggestionsProps extends Omit<TextareaHTMLAttributes<HTMLTextAreaElement>, 'onChange'> {
  label?: string;
  value: string;
  onChange: (e: ChangeEvent<HTMLTextAreaElement>) => void;
  enableWeightControl?: boolean;
  rows?: number;
  tagSeparator?: "comma" | "newline";  // Default: "comma"
  resizeStorageKey?: string;
  suggestionMode?: "tags" | "natural-language" | "h3";
}

/**
 * TextareaWithTagSuggestions - Textarea with tag autocompletion
 * Features:
 * - Tag suggestions while typing
 * - Up/Down arrow keys to navigate suggestions
 * - Enter/Tab to accept suggestion
 * - Ctrl+Backspace to delete tag at cursor
 */
const TextareaWithTagSuggestions = forwardRef<HTMLTextAreaElement, TextareaWithTagSuggestionsProps>(({
  label,
  value,
  onChange,
  enableWeightControl = false,
  rows = 4,
  tagSeparator = "comma",
  suggestionMode = "tags",
  onKeyDown: externalOnKeyDown,
  onMouseDown: externalOnMouseDown,
  ...props
}, forwardedRef) => {
  const [suggestions, setSuggestions] = useState<TagSuggestion[]>([]);
  // Which suggestions are already tags in the prompt; shown, never refused.
  const [presentInPrompt, setPresentInPrompt] = useState<boolean[]>([]);
  // Start offset of the tag whose suggestions were dismissed with Escape.
  const dismissedTagStartRef = useRef<number | null>(null);
  const [selectedIndex, setSelectedIndex] = useState(-1);
  const [suggestionsPosition, setSuggestionsPosition] = useState({ top: 0, left: 0 });
  const [filterMode, setFilterMode] = useState<TagFilterMode>('all');
  const [h3EditingMode, setH3EditingMode] = useState<H3PromptEditingMode>("natural-language");
  const internalTextareaRef = useRef<HTMLTextAreaElement | null>(null);
  const searchTimeoutRef = useRef<NodeJS.Timeout | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const tagFeaturesEnabled = suggestionMode === "tags"
    || (suggestionMode === "h3" && h3EditingMode === "tags");

  useEffect(() => {
    if (suggestionMode !== "h3") return;
    setH3EditingMode(readH3PromptEditingMode());
    const update = (event: Event) => {
      setH3EditingMode((event as CustomEvent<H3PromptEditingMode>).detail);
    };
    window.addEventListener("h3-prompt-editing-mode", update);
    return () => window.removeEventListener("h3-prompt-editing-mode", update);
  }, [suggestionMode]);

  useEffect(() => {
    if (tagFeaturesEnabled) return;
    setSuggestions([]);
    setSelectedIndex(-1);
    setFilterMode("all");
    if (searchTimeoutRef.current) clearTimeout(searchTimeoutRef.current);
  }, [tagFeaturesEnabled]);

  // Undo/Redo history management (max 50 entries)
  const [history, setHistory] = useState<Array<{ text: string; cursorPos: number }>>([]);
  const [historyIndex, setHistoryIndex] = useState(0);
  const isUndoRedoRef = useRef(false); // Flag to prevent adding to history during undo/redo
  const lastValueRef = useRef<string>(""); // Track last value to detect external changes
  const isTagOperationRef = useRef(false); // Flag to prevent double history during tag operations

  // Expose the internal textarea ref to parent components
  useImperativeHandle(forwardedRef, () => internalTextareaRef.current as HTMLTextAreaElement);

  useEffect(() => {
    if (containerRef.current) {
      const textarea = containerRef.current.querySelector("textarea");
      if (textarea) {
        internalTextareaRef.current = textarea as HTMLTextAreaElement;
      }
    }
  }, []);

  // Validate selectedIndex when suggestions change
  useEffect(() => {
    if (suggestions.length === 0) {
      if (selectedIndex !== -1) {
        setSelectedIndex(-1);
      }
    } else if (selectedIndex >= suggestions.length) {
      // Nothing is preselected: Enter keeps its newline until a suggestion is chosen.
      setSelectedIndex(-1);
    }
  }, [suggestions, selectedIndex]);

  const getCursorCoordinates = (textarea: HTMLTextAreaElement, position: number) => {
    const style = window.getComputedStyle(textarea);
    const rect = textarea.getBoundingClientRect();

    const mirror = document.createElement('div');
    const mirrorStyle = mirror.style;

    // Copy all relevant styles from textarea to mirror
    const properties = [
      'boxSizing', 'width', 'fontFamily', 'fontSize', 'fontWeight',
      'fontStyle', 'letterSpacing', 'textTransform', 'wordSpacing',
      'textIndent', 'whiteSpace', 'lineHeight', 'padding', 'border',
    ];

    properties.forEach(prop => {
      mirrorStyle.setProperty(prop, style.getPropertyValue(prop));
    });

    mirrorStyle.position = 'absolute';
    mirrorStyle.visibility = 'hidden';
    mirrorStyle.whiteSpace = 'pre-wrap'; // Important: match textarea wrapping
    mirrorStyle.wordWrap = 'break-word';
    mirrorStyle.overflowWrap = 'break-word';
    mirrorStyle.top = '0';
    mirrorStyle.left = '0';

    document.body.appendChild(mirror);

    const textBeforeCursor = textarea.value.substring(0, position);
    mirror.textContent = textBeforeCursor;

    const cursorSpan = document.createElement('span');
    cursorSpan.textContent = '|'; // Placeholder character
    mirror.appendChild(cursorSpan);

    const cursorRect = cursorSpan.getBoundingClientRect();
    const mirrorRect = mirror.getBoundingClientRect();

    const relativeTop = cursorRect.top - mirrorRect.top;
    const relativeLeft = cursorRect.left - mirrorRect.left;

    document.body.removeChild(mirror);

    const paddingTop = parseFloat(style.paddingTop) || 0;
    const paddingLeft = parseFloat(style.paddingLeft) || 0;
    const lineHeight = parseFloat(style.lineHeight) || parseFloat(style.fontSize) * 1.5;

    return {
      top: rect.top + paddingTop + relativeTop - textarea.scrollTop + lineHeight,
      left: rect.left + paddingLeft + relativeLeft,
    };
  };

  const tagStartAt = (text: string, cursorPos: number) => {
    let start = cursorPos;
    while (start > 0 && text[start - 1] !== ',' && text[start - 1] !== '\n') start--;
    return start;
  };

  const markPresent = (results: TagSuggestion[], text: string, cursorPos: number) => {
    const keys = getPromptTagKeys(text, { start: tagStartAt(text, cursorPos), end: cursorPos });
    setPresentInPrompt(results.map((result) => keys.has(normalizeTagForMatching(result.tag))));
  };

  const closeSuggestions = () => {
    if (searchTimeoutRef.current) clearTimeout(searchTimeoutRef.current);
    setSuggestions([]);
    setSelectedIndex(-1);
    setFilterMode('all');
  };

  // Search for tag suggestions
  const updateSuggestions = async (text: string, cursorPos: number) => {
    // Clear previous timeout immediately
    if (searchTimeoutRef.current) {
      clearTimeout(searchTimeoutRef.current);
      searchTimeoutRef.current = null;
    }

    const currentTag = getCurrentTag(text, cursorPos);
    console.log('[TagSuggestions] Current tag:', currentTag, 'at position:', cursorPos);

    // If no tag or tag too short, clear suggestions immediately
    if (currentTag.trim().length < 2) {
      setSuggestions([]);
      setSelectedIndex(-1);
      return;
    }

    // Escape keeps this tag's suggestions closed until typing moves to another tag.
    const tagStart = tagStartAt(text, cursorPos);
    if (dismissedTagStartRef.current === tagStart) {
      setSuggestions([]);
      setSelectedIndex(-1);
      return;
    }
    dismissedTagStartRef.current = null;

    // Debounce search with 150ms delay (optimized with indexed search)
    searchTimeoutRef.current = setTimeout(async () => {
      console.log('[TagSuggestions] Searching for:', currentTag, 'with filter:', filterMode);
      const results = await searchTags(currentTag, 20, filterMode);
      console.log('[TagSuggestions] Found results:', results.length);

      const textarea = internalTextareaRef.current;
      if (textarea && textarea.tagName === "TEXTAREA") {
        const latestTag = getCurrentTag(textarea.value, textarea.selectionStart);
        // Only show results if the tag hasn't changed
        if (latestTag === currentTag) {
          // Don't show suggestions if the only result is an exact match
          const currentTagLower = currentTag.toLowerCase().replace(/_/g, ' ');
          const hasOnlyExactMatch = results.length === 1 &&
            results[0].tag.toLowerCase().replace(/_/g, ' ') === currentTagLower;

          if (hasOnlyExactMatch) {
            console.log('[TagSuggestions] Only exact match found, hiding suggestions');
            setSuggestions([]);
            setSelectedIndex(-1);
          } else {
            console.log('[TagSuggestions] Showing suggestions:', results.length);
            setSuggestions(results);
            markPresent(results, textarea.value, textarea.selectionStart);
            setSelectedIndex(-1);

            if (results.length > 0) {
              const coords = getCursorCoordinates(textarea, cursorPos);
              setSuggestionsPosition({
                top: coords.top,
                left: coords.left,
              });
            }
          }
        }
      }
    }, 150); // Optimized delay with indexed search
  };

  // Track external changes to value (e.g., from "send to", initial load, etc.)
  useEffect(() => {
    // Check if value changed externally (not from undo/redo or tag operations)
    if (value !== lastValueRef.current && !isUndoRedoRef.current && !isTagOperationRef.current) {
      const textarea = internalTextareaRef.current;
      const cursorPos = textarea?.selectionStart || 0;

      // If history is empty, initialize it
      if (history.length === 0) {
        setHistory([{ text: value, cursorPos }]);
        setHistoryIndex(0);
        lastValueRef.current = value;
      } else {
        // Value changed externally, add as new history entry
        // This handles "send to" and other external updates
        const newHistory = history.slice(0, historyIndex + 1);
        newHistory.push({ text: value, cursorPos });

        if (newHistory.length > 50) {
          newHistory.shift();
          setHistoryIndex(49);
        } else {
          setHistoryIndex(newHistory.length - 1);
        }

        setHistory(newHistory);
        lastValueRef.current = value;
      }
    }
  }, [value, history, historyIndex]);

  // Add new state to history after an operation
  const addToHistory = (text: string, cursorPos: number) => {
    if (isUndoRedoRef.current) {
      // Don't add to history if this is from undo/redo
      return;
    }

    lastValueRef.current = text; // Update last value tracker

    setHistory((prevHistory) => {
      // Remove any entries after current index (when user makes new change after undo)
      const newHistory = prevHistory.slice(0, historyIndex + 1);
      newHistory.push({ text, cursorPos });
      // Limit to 50 entries
      if (newHistory.length > 50) {
        newHistory.shift();
        // Don't increment index if we removed from start
        setHistoryIndex(49);
        return newHistory;
      }
      setHistoryIndex(newHistory.length - 1);
      return newHistory;
    });
  };

  // Undo operation (Ctrl+Z)
  const handleUndo = () => {
    if (historyIndex <= 0) return; // Nothing to undo

    const prevState = history[historyIndex - 1];
    isUndoRedoRef.current = true;
    lastValueRef.current = prevState.text; // Update last value tracker

    const textarea = internalTextareaRef.current;
    if (textarea && textarea.tagName === "TEXTAREA") {
      const syntheticEvent = {
        target: { ...textarea, value: prevState.text },
        currentTarget: { ...textarea, value: prevState.text },
      } as ChangeEvent<HTMLTextAreaElement>;

      onChange(syntheticEvent);

      setTimeout(() => {
        textarea.selectionStart = prevState.cursorPos;
        textarea.selectionEnd = prevState.cursorPos;
        isUndoRedoRef.current = false;
      }, 0);
    }

    setHistoryIndex((prev) => prev - 1);
  };

  // Redo operation (Ctrl+Shift+Z)
  const handleRedo = () => {
    if (historyIndex >= history.length - 1) return; // Nothing to redo

    const nextState = history[historyIndex + 1];
    isUndoRedoRef.current = true;
    lastValueRef.current = nextState.text; // Update last value tracker

    const textarea = internalTextareaRef.current;
    if (textarea && textarea.tagName === "TEXTAREA") {
      const syntheticEvent = {
        target: { ...textarea, value: nextState.text },
        currentTarget: { ...textarea, value: nextState.text },
      } as ChangeEvent<HTMLTextAreaElement>;

      onChange(syntheticEvent);

      setTimeout(() => {
        textarea.selectionStart = nextState.cursorPos;
        textarea.selectionEnd = nextState.cursorPos;
        isUndoRedoRef.current = false;
      }, 0);
    }

    setHistoryIndex((prev) => prev + 1);
  };

  const handleChange = (e: ChangeEvent<HTMLTextAreaElement>) => {
    onChange(e);
    if (!tagFeaturesEnabled) {
      setSuggestions([]);
      return;
    }
    const cursorPos = e.target.selectionStart;

    // Get current tag to check if it changed
    const currentTag = getCurrentTag(e.target.value, cursorPos);
    const previousTag = suggestions.length > 0 ? getCurrentTag(value, cursorPos) : '';

    // If tag changed, clear suggestions immediately to prevent showing stale results
    if (currentTag !== previousTag) {
      setSuggestions([]);
      setSelectedIndex(-1);
      setFilterMode('all'); // Reset filter when tag changes
    }

    updateSuggestions(e.target.value, cursorPos);
  };

  // Handle filter change (recursively skip filters with no results)
  const handleFilterChange = async (direction: 'next' | 'prev', startMode?: TagFilterMode, visited: Set<TagFilterMode> = new Set()) => {
    const textarea = internalTextareaRef.current;
    if (!textarea || textarea.tagName !== "TEXTAREA") return;

    const cursorPos = textarea.selectionStart;
    const currentTag = getCurrentTag(value, cursorPos);
    if (currentTag.length < 2) return;

    // Use startMode if provided (for recursion), otherwise use current filterMode
    const currentMode = startMode || filterMode;

    // Prevent infinite loop - if we've visited all modes, stop
    if (visited.has(currentMode)) {
      console.log('[TagSuggestions] All filters visited, stopping cycle');
      return;
    }
    visited.add(currentMode);

    const newFilterMode = direction === 'next'
      ? getNextFilterMode(currentMode)
      : getPreviousFilterMode(currentMode);

    console.log('[TagSuggestions] Filter changed:', currentMode, '->', newFilterMode);

    // Try searching with the new filter
    const results = await searchTags(currentTag, 20, newFilterMode);

    const latestTag = getCurrentTag(textarea.value, textarea.selectionStart);
    if (latestTag !== currentTag) {
      console.log('[TagSuggestions] Tag changed during search, aborting');
      return;
    }

    const currentTagLower = currentTag.toLowerCase().replace(/_/g, ' ');
    const hasOnlyExactMatch = results.length === 1 &&
      results[0].tag.toLowerCase().replace(/_/g, ' ') === currentTagLower;

    // If no results or only exact match, skip to next filter
    if (results.length === 0 || hasOnlyExactMatch) {
      console.log('[TagSuggestions] No results in filter:', newFilterMode, '- skipping to next');
      // Recursively try next filter
      await handleFilterChange(direction, newFilterMode, visited);
    } else {
      // Found results, update state
      setFilterMode(newFilterMode);
      setSuggestions(results);
      markPresent(results, textarea.value, textarea.selectionStart);
      setSelectedIndex(-1);
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (externalOnKeyDown) {
      externalOnKeyDown(e);
      // If external handler prevented default or stopped propagation, respect that
      if (e.defaultPrevented) {
        return;
      }
    }

    if (!tagFeaturesEnabled) return;

    // Alt+Right: Next filter (when suggestions are visible)
    if (e.altKey && e.key === "ArrowRight" && suggestions.length > 0) {
      e.preventDefault();
      handleFilterChange('next');
      return;
    }

    // Alt+Left: Previous filter (when suggestions are visible)
    if (e.altKey && e.key === "ArrowLeft" && suggestions.length > 0) {
      e.preventDefault();
      handleFilterChange('prev');
      return;
    }

    // Ctrl+Z: Undo
    if (e.ctrlKey && !e.shiftKey && e.key === "z") {
      e.preventDefault();
      handleUndo();
      return;
    }

    // Ctrl+Shift+Z: Redo
    if (e.ctrlKey && e.shiftKey && e.key === "Z") {
      e.preventDefault();
      handleRedo();
      return;
    }

    // Ctrl+Home: Move cursor to start
    if (e.ctrlKey && e.key === "Home") {
      e.preventDefault();
      const textarea = e.currentTarget;
      textarea.selectionStart = 0;
      textarea.selectionEnd = 0;
      return;
    }

    // Ctrl+End: Move cursor to end
    if (e.ctrlKey && e.key === "End") {
      e.preventDefault();
      const textarea = e.currentTarget;
      const endPos = textarea.value.length;
      textarea.selectionStart = endPos;
      textarea.selectionEnd = endPos;
      return;
    }

    // Ctrl+Shift+Left: Swap tag with previous tag
    if (e.ctrlKey && e.shiftKey && e.key === "ArrowLeft") {
      e.preventDefault();
      const textarea = e.currentTarget;
      const cursorPos = textarea.selectionStart;

      const result = swapTagWithAdjacent(value, cursorPos, 'left');

      if (result) {
        isTagOperationRef.current = true;
        lastValueRef.current = result.text;

        const syntheticEvent = {
          target: { ...textarea, value: result.text },
          currentTarget: { ...textarea, value: result.text },
        } as ChangeEvent<HTMLTextAreaElement>;

        onChange(syntheticEvent);

        // Add new state to history AFTER swap
        setTimeout(() => {
          textarea.selectionStart = result.cursorPos;
          textarea.selectionEnd = result.cursorPos;
          addToHistory(result.text, result.cursorPos);
          isTagOperationRef.current = false;
        }, 0);
      }

      return;
    }

    // Ctrl+Shift+Right: Swap tag with next tag
    if (e.ctrlKey && e.shiftKey && e.key === "ArrowRight") {
      e.preventDefault();
      const textarea = e.currentTarget;
      const cursorPos = textarea.selectionStart;

      const result = swapTagWithAdjacent(value, cursorPos, 'right');

      if (result) {
        isTagOperationRef.current = true;
        lastValueRef.current = result.text;

        const syntheticEvent = {
          target: { ...textarea, value: result.text },
          currentTarget: { ...textarea, value: result.text },
        } as ChangeEvent<HTMLTextAreaElement>;

        onChange(syntheticEvent);

        // Add new state to history AFTER swap
        setTimeout(() => {
          textarea.selectionStart = result.cursorPos;
          textarea.selectionEnd = result.cursorPos;
          addToHistory(result.text, result.cursorPos);
          isTagOperationRef.current = false;
        }, 0);
      }

      return;
    }

    // Ctrl+Left: Jump to previous delimiter
    if (e.ctrlKey && !e.shiftKey && e.key === "ArrowLeft") {
      e.preventDefault();
      const textarea = e.currentTarget;
      const cursorPos = textarea.selectionStart;

      const newPos = jumpToPreviousDelimiter(value, cursorPos);
      textarea.selectionStart = newPos;
      textarea.selectionEnd = newPos;

      return;
    }

    // Ctrl+Right: Jump to next delimiter
    if (e.ctrlKey && !e.shiftKey && e.key === "ArrowRight") {
      e.preventDefault();
      const textarea = e.currentTarget;
      const cursorPos = textarea.selectionStart;

      const newPos = jumpToNextDelimiter(value, cursorPos);
      textarea.selectionStart = newPos;
      textarea.selectionEnd = newPos;

      return;
    }

    // Ctrl+Backspace: Delete tag at cursor
    if (e.ctrlKey && e.key === "Backspace") {
      e.preventDefault();
      const textarea = e.currentTarget;
      const cursorPos = textarea.selectionStart;

      const result = deleteTagAtCursor(value, cursorPos);

      const syntheticEvent = {
        ...e,
        target: { ...textarea, value: result.text },
        currentTarget: { ...textarea, value: result.text },
      } as ChangeEvent<HTMLTextAreaElement>;

      onChange(syntheticEvent);

      // Add new state to history AFTER deletion
      setTimeout(() => {
        textarea.selectionStart = result.cursorPos;
        textarea.selectionEnd = result.cursorPos;
        addToHistory(result.text, result.cursorPos);
      }, 0);

      setSuggestions([]);
      return;
    }

    if (suggestions.length > 0) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        setSelectedIndex((prev) => (prev < 0 || prev >= suggestions.length - 1 ? 0 : prev + 1));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setSelectedIndex((prev) => (prev <= 0 ? suggestions.length - 1 : prev - 1));
      } else if (e.key === "Enter") {
        // Only an explicitly chosen suggestion takes Enter; otherwise it stays a newline.
        if (selectedIndex >= 0 && selectedIndex < suggestions.length) {
          e.preventDefault();
          acceptSuggestion(suggestions[selectedIndex].tag);
        }
      } else if (e.key === "Tab") {
        e.preventDefault();
        acceptSuggestion(suggestions[selectedIndex >= 0 && selectedIndex < suggestions.length ? selectedIndex : 0].tag);
      } else if (["ArrowLeft", "ArrowRight", "Home", "End", "PageUp", "PageDown"].includes(e.key)) {
        // Moving the caret means the user left this tag; close without consuming the key.
        closeSuggestions();
      } else if (e.key === "Delete") {
        if (selectedIndex >= 0 && selectedIndex < suggestions.length) {
          e.preventDefault();
          const tagToRemove = suggestions[selectedIndex].tag;
          removeFromRecentTags(tagToRemove);
          console.log(`[TagSuggestions] Removed "${tagToRemove}" from recent history`);
          // Refresh suggestions to reflect the change
          const textarea = internalTextareaRef.current;
          if (textarea && textarea.tagName === "TEXTAREA") {
            updateSuggestions(value, textarea.selectionStart);
          }
        }
      } else if (e.key === "Escape") {
        const textarea = e.currentTarget;
        dismissedTagStartRef.current = tagStartAt(textarea.value, textarea.selectionStart);
        closeSuggestions();
      }
    }
  };

  // Accept a suggestion
  const acceptSuggestion = (tag: string) => {
    if (!internalTextareaRef.current) return;

    const textarea = internalTextareaRef.current;
    if (textarea.tagName !== "TEXTAREA") return;

    const cursorPos = textarea.selectionStart;
    let result = replaceCurrentTag(value, cursorPos, tag);

    // For newline separator mode, replace the trailing ", " with "\n"
    if (tagSeparator === "newline") {
      const tagEnd = result.text.indexOf(tag, Math.max(0, result.cursorPos - tag.length - 5));
      if (tagEnd >= 0) {
        const afterTag = tagEnd + tag.length;
        const trailing = result.text.substring(afterTag);
        // Replace ", " or "," at the start of trailing with "\n"
        const cleaned = trailing.replace(/^,\s*/, "\n");
        result = {
          text: result.text.substring(0, afterTag) + cleaned,
          cursorPos: afterTag + 1,  // After the newline
        };
      }
    }

    addToRecentTags(tag);

    const syntheticEvent = {
      target: { ...textarea, value: result.text },
      currentTarget: { ...textarea, value: result.text },
    } as ChangeEvent<HTMLTextAreaElement>;

    onChange(syntheticEvent);

    // Add new state to history AFTER accepting suggestion
    setTimeout(() => {
      textarea.selectionStart = result.cursorPos;
      textarea.selectionEnd = result.cursorPos;
      textarea.focus();
      addToHistory(result.text, result.cursorPos);
    }, 0);

    setSuggestions([]);
    setSelectedIndex(-1);
    setFilterMode('all'); // Reset filter to 'all' when suggestions are hidden
  };

  const handleBlur = () => {
    // Use setTimeout to allow click on suggestion to register before clearing
    setTimeout(() => {
      setSuggestions([]);
      setSelectedIndex(-1);
      setFilterMode('all'); // Reset filter to 'all' when suggestions are hidden
    }, 200);
  };

  return (
    <div className="relative" ref={containerRef}>
      <Textarea
        label={label}
        value={value}
        onChange={handleChange}
        onKeyDown={handleKeyDown}
        onMouseDown={(e) => {
          // A click moves the caret elsewhere; the open list belongs to the old position.
          closeSuggestions();
          externalOnMouseDown?.(e);
        }}
        onBlur={handleBlur}
        enableWeightControl={enableWeightControl}
        rows={rows}
        {...props}
      />

      {tagFeaturesEnabled && suggestions.length > 0 && (
        <TagSuggestions
          suggestions={suggestions}
          presentInPrompt={presentInPrompt}
          selectedIndex={selectedIndex}
          onSelect={acceptSuggestion}
          position={suggestionsPosition}
          filterMode={filterMode}
          onFilterChange={handleFilterChange}
        />
      )}
    </div>
  );
});

TextareaWithTagSuggestions.displayName = 'TextareaWithTagSuggestions';

export default TextareaWithTagSuggestions;
