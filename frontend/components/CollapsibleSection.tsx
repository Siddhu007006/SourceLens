"use client";
import { useEffect, useId, useState, type ReactNode } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
export default function CollapsibleSection({ title, storageKey, defaultOpen = true, children }: {
    title: string;
    storageKey: string;
    defaultOpen?: boolean;
    children: ReactNode;
}) {
    const [open, setOpen] = useState(defaultOpen);
    const id = useId();
    useEffect(() => { try {
        const v = localStorage.getItem(storageKey);
        if (v !== null)
            setOpen(v === "true");
    }
    catch { } }, [storageKey]);
    return <section className="sl-section"><button type="button" className="sl-section-heading" aria-expanded={open} aria-controls={id} onClick={() => { const next = !open; setOpen(next); try {
        localStorage.setItem(storageKey, String(next));
    }
    catch { } }}>{title}{open ? <ChevronDown size={16}/> : <ChevronRight size={16}/>}</button><div id={id} hidden={!open}>{children}</div></section>;
}