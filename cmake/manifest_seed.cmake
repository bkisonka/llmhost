# Затравка манифеста: копируем в билд-каталог только если манифеста там ещё нет.
# Живой пин (manifest.json / manifest-sd.json рядом с бинарником) принадлежит
# каналу «lhctl engine update» / «lhctl engine install sd» и обновляется вне
# сборки; пересборка не имеет права его перезаписывать — иначе демон
# отчитывается не тем релизом, который установлен (расхождение теперь видно в
# /v0/engine, но лучше его не создавать). Проверяется имя ИМЕННО копируемого
# файла: жёсткий «manifest.json» глушил затравку manifest-sd.json навсегда.
get_filename_component(NAME "${SRC}" NAME)
if(NOT EXISTS "${DST}/${NAME}")
  file(COPY "${SRC}" DESTINATION "${DST}")
endif()
