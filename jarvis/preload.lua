-- Музыка без пауз: пока играет трек, следующие целиком качаются в cache (media.CACHE), и ссылка в плейлисте
-- меняется на файл. Без этого mpv ищет каждый трек через yt-dlp в момент, когда он уже должен играть: 5–9 с тишины.
-- Текущий тоже качается, если играет по ссылке: в другой раз он начнётся сразу.
-- Готовое (bitingsock/ytdl-preload) не взяли: 500 строк ради видео, глав и Windows, файлы в /tmp без имени трека.
local utils = require "mp.utils"
local cache = mp.get_opt("jarvis-cache")
local ytdl = mp.get_opt("jarvis-ytdl") or "yt-dlp"
local job          -- {id = ссылка, cmd = команда mpv}
local failed = {}  -- не скачались: второй раз не пробуем, сыграют по ссылке как раньше

local function entry(i)
    local url = i >= 0 and mp.get_property("playlist/" .. i .. "/filename") or ""
    return url, url:match("[?&]v=([%w_-]+)") or url:match("youtu%.be/([%w_-]+)")
end

-- Название лежит рядом с файлом (<id>.title): mpv знает его только у трека, который уже играл.
local function title_of(id, found)
    local path = cache .. "/" .. id .. ".title"
    local f = io.open(path)
    if f then
        local title = f:read("*l")
        f:close()
        return title or id
    end
    f = found and io.open(path, "w")
    if f then
        f:write(found)
        f:close()
    end
    return found or id
end

local function use_file(id, found)
    local now, title = mp.get_property_number("playlist-pos", -1), title_of(id, found)
    for i = mp.get_property_number("playlist-count", 0) - 1, 0, -1 do
        local _, found = entry(i)
        if found == id and i ~= now then
            mp.command_native({"loadfile", cache .. "/" .. id, "insert-at", i, {["force-media-title"] = title}})
            mp.commandv("playlist-remove", i + 1)
        end
    end
end

local function preload()
    local pos = mp.get_property_number("playlist-pos", -1)
    if pos < 0 then return end
    local want
    for _, i in ipairs({pos + 1, pos, pos + 2}) do
        local url, id = entry(i)
        if id and not failed[id] then
            if utils.file_info(cache .. "/" .. id) then
                if i ~= pos then use_file(id) end
            elseif not want then
                want = {id = id, url = url}
            end
        end
    end
    if not want or (job and job.id == want.id) then return end
    if job then mp.abort_async_command(job.cmd) end
    local this = {id = want.id}
    job = this
    this.cmd = mp.command_native_async({name = "subprocess", playback_only = false, capture_stdout = true, args = {
        ytdl, "-q", "--no-warnings", "--no-simulate", "--no-playlist", "--no-mtime", "--max-filesize", "100M",
        "-f", "bestaudio/best", "-o", cache .. "/%(id)s", "--print", "%(title)s", "--", want.url,
    }}, function(_, res)
        if job ~= this then return end  -- переключили трек, качаем уже другой
        job = nil
        if utils.file_info(cache .. "/" .. this.id) then
            use_file(this.id, res and res.stdout and res.stdout:match("[^\n]+"))
        else
            failed[this.id] = true
        end
        preload()
    end)
end

mp.register_event("file-loaded", preload)
