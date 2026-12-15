"use client"

import * as React from "react"
import { cn } from "cn"
import { Dialog as DialogPrimitive } from "radix-ui"
import { XIcon } from "lucide-react"

import { Button } from "@/components/ui/button"

const DialogCloseContext = React.createContext<(() => void) | undefined>(undefined)

/** Hộp thoại giữa màn hình: Esc / bấm nền mờ để đóng, không bao giờ bị đóng khi thao tác với AI Copilot. */
function Dialog({ modal = false, onOpenChange, ...props }: React.ComponentProps<typeof DialogPrimitive.Root>) {
  const close = React.useCallback(() => onOpenChange?.(false), [onOpenChange])
  return (
    <DialogCloseContext.Provider value={close}>
      <DialogPrimitive.Root data-slot="dialog" modal={modal} onOpenChange={onOpenChange} {...props} />
    </DialogCloseContext.Provider>
  )
}

function DialogContent({
  className,
  children,
  onPointerDownOutside,
  onInteractOutside,
  onFocusOutside,
  ...props
}: React.ComponentProps<typeof DialogPrimitive.Content>) {
  const close = React.useContext(DialogCloseContext)
  return (
    <DialogPrimitive.Portal>
      <div
        data-slot="dialog-overlay"
        aria-hidden
        onClick={() => close?.()}
        className="fixed inset-0 z-40 bg-black/40 backdrop-blur-xs"
      />
      <DialogPrimitive.Content
        data-slot="dialog-content"
        onPointerDownOutside={(e) => {
          e.preventDefault()
          onPointerDownOutside?.(e)
        }}
        onInteractOutside={(e) => {
          e.preventDefault()
          onInteractOutside?.(e)
        }}
        onFocusOutside={(e) => {
          e.preventDefault()
          onFocusOutside?.(e)
        }}
        className={cn(
          "fixed top-1/2 left-1/2 z-40 grid max-h-[calc(100svh-2rem)] w-[calc(100vw-2rem)] max-w-3xl -translate-x-1/2 -translate-y-1/2 grid-rows-[auto_minmax(0,1fr)] gap-4 rounded-2xl border bg-popover p-5 text-sm text-popover-foreground shadow-lg duration-150 md:in-[body.copilot-open]:left-[calc(50%-200px)] md:in-[body.copilot-open]:max-w-[min(56rem,calc(100vw-440px))] data-open:animate-in data-open:fade-in-0 data-open:zoom-in-95 data-closed:animate-out data-closed:fade-out-0 data-closed:zoom-out-95",
          className
        )}
        {...props}
      >
        {children}
        <DialogPrimitive.Close asChild>
          <Button variant="ghost" className="absolute top-3 right-3" size="icon-sm">
            <XIcon />
            <span className="sr-only">Đóng</span>
          </Button>
        </DialogPrimitive.Close>
      </DialogPrimitive.Content>
    </DialogPrimitive.Portal>
  )
}

function DialogTitle({ className, ...props }: React.ComponentProps<typeof DialogPrimitive.Title>) {
  return (
    <DialogPrimitive.Title data-slot="dialog-title" className={cn("m-0 pr-8 text-base font-semibold", className)} {...props} />
  )
}

function DialogDescription({ className, ...props }: React.ComponentProps<typeof DialogPrimitive.Description>) {
  return (
    <DialogPrimitive.Description
      data-slot="dialog-description"
      className={cn("text-sm text-muted-foreground", className)}
      {...props}
    />
  )
}

export { Dialog, DialogContent, DialogDescription, DialogTitle }
